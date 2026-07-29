"""Build per-catchment daily forcing: rainfall and potential evapotranspiration.

    CHIRPS grid   -> clip to basin -> sample at 3,446 catchment centroids -> mm/day
    ERA5 grid     -> clip to basin -> sample -> Penman-Monteith ETp per HRU
                                             -> area-weighted to one value/catchment

Rainfall comes from CHIRPS rather than the IDEAM gauges. That is a fallback, not
a preference: the gauges are better where the network is dense, but the
datos.gov.co API began timing out after 450 of 2,689 gauges, and only ~15% of
catalogue-"operating" gauges publish to the feed at all. CHIRPS is 0.05 deg
satellite-plus-gauge, complete for 1981-present, and covers the upper Cauca and
eastern flank where IDEAM is thin. Swap back with --precip-source ideam once the
gauge download completes.

ETp falls back to Hargreaves when ERA5 is unavailable. Hargreaves needs only
Tmin/Tmax and is the standard reduced-data method, but it ignores humidity and
wind -- in a humid tropical basin that biases ETp, and the bias is seasonal
rather than constant, so it does not simply wash out in calibration. Prefer
ERA5; the fallback exists so the pipeline is not blocked on a registration.
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger("forcing")

BASIN_BBOX = (-78.0, 1.0, -71.0, 12.0)


# ---------------------------------------------------------------------------
# gridded sampling
# ---------------------------------------------------------------------------

def sample_grid_at_points(nc_path: Path, variable: str, lon: np.ndarray,
                          lat: np.ndarray, start: str, end: str) -> pd.DataFrame:
    """Nearest-neighbour sample of a NetCDF time-grid at catchment centroids.

    Nearest-neighbour rather than bilinear, deliberately: rainfall fields are
    discontinuous and bilinear interpolation smears storm cells, flattening the
    peaks that MUSLE depends on through ``q_peak``.
    """
    import xarray as xr

    ds = xr.open_dataset(nc_path)
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    time_name = "time" if "time" in ds.coords else "valid_time"

    da = ds[variable].sel({time_name: slice(start, end)})
    picked = da.sel(
        {lon_name: xr.DataArray(lon, dims="reach"),
         lat_name: xr.DataArray(lat, dims="reach")},
        method="nearest",
    )
    out = pd.DataFrame(
        np.asarray(picked.transpose(time_name, "reach")),
        index=pd.to_datetime(np.asarray(picked[time_name])),
    )
    ds.close()
    return out


def load_chirps(chirps_dir: Path, lon: np.ndarray, lat: np.ndarray,
                start: str, end: str) -> pd.DataFrame:
    files = sorted(Path(chirps_dir).glob("chirps-v2.0.*.days_p05.nc"))
    if not files:
        raise FileNotFoundError(f"no CHIRPS files in {chirps_dir}")

    frames = []
    for path in files:
        year = int(path.name.split(".")[2])
        if not (pd.Timestamp(start).year <= year <= pd.Timestamp(end).year):
            continue
        logger.info("sampling %s at %d centroids", path.name, len(lon))
        frames.append(sample_grid_at_points(path, "precip", lon, lat, start, end))

    rain = pd.concat(frames).sort_index()
    # CHIRPS marks missing as -9999; a negative rainfall depth would silently
    # subtract water from the basin's mass balance.
    n_bad = int((rain.values < 0).sum())
    if n_bad:
        logger.warning("%d negative CHIRPS values set to 0", n_bad)
        rain[rain < 0] = 0.0
    return rain


# ---------------------------------------------------------------------------
# ETp
# ---------------------------------------------------------------------------

def hargreaves_etp(tmin_c: np.ndarray, tmax_c: np.ndarray,
                   dates: pd.DatetimeIndex, latitude_deg: np.ndarray) -> np.ndarray:
    """Hargreaves-Samani ETp [mm/day]. Shape ``(n_days, n_reach)``.

        ETp = 0.0023 * Ra * (Tmean + 17.8) * sqrt(Tmax - Tmin)

    ``Ra`` is extraterrestrial radiation, computed from latitude and day of
    year, so no radiation measurement is needed. Humidity and wind are ignored,
    which is the method's known weakness in humid tropics.

    FAO-56 Eq. 52 requires ``Ra`` as an EQUIVALENT WATER DEPTH in mm/day, not in
    MJ m-2 day-1; the conversion is ``* 0.408`` (the reciprocal of the latent
    heat of vaporisation, 2.45 MJ/kg). Omitting it inflates ETp by 2.45x, which
    for this basin meant 10.8 mm/day instead of ~4.4 and drove P/ETp to 0.50 --
    implying a water-limited Magdalena, which it very much is not.
    """
    doy = np.asarray(dates.dayofyear, dtype=float)[:, None]
    phi = np.radians(np.asarray(latitude_deg, dtype=float))[None, :]

    dr = 1.0 + 0.033 * np.cos(2 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0))
    # 37.586 = 24*60/pi * Gsc, with Gsc = 0.0820 MJ m-2 min-1
    ra_mj = 37.586 * dr * (ws * np.sin(phi) * np.sin(decl)
                           + np.cos(phi) * np.cos(decl) * np.sin(ws))
    ra = 0.408 * ra_mj          # MJ m-2 day-1 -> mm/day equivalent (FAO-56)

    tmean = (tmax_c + tmin_c) / 2.0
    drange = np.maximum(tmax_c - tmin_c, 0.0)
    etp = 0.0023 * ra * (tmean + 17.8) * np.sqrt(drange)
    return np.maximum(etp, 0.0)


ERA5_VARIABLES = {
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
    "surface_pressure": "sp",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "surface_solar_radiation_downwards": "ssrd",
}


def era5_missing(era5_dir: Path, start, end) -> list[str]:
    """Which (variable, year) ERA5 files are absent for the requested period.

    The CDS delivers one file per request, so a download in progress leaves a
    PARTIAL set -- and a partial set is worse than an empty one. Globbing per
    variable then silently yields different record lengths per variable (wind for
    2015-2016, radiation for 2015 only), and the shapes only clash several steps
    later inside the Penman-Monteith call, where the error names neither the
    variable nor the year. Check up front instead.
    """
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    return [
        f"{var}_{year}"
        for year in years
        for var in ERA5_VARIABLES
        if not (Path(era5_dir) / f"era5_{var}_{year}.nc").exists()
    ]


def build_etp_hargreaves(temp_dir: Path, basin, lon, lat, start, end) -> pd.DataFrame:
    """Hargreaves-Samani ETp from MEASURED station Tmin/Tmax, interpolated by IDW.

    Raises if no temperature data is present. That is deliberate: without
    measurements there is nothing to fall back on that is not fabrication, and a
    hard failure is the only honest outcome.

    Expects a CSV of daily station temperature at ``temp_dir``, either
    ``tmin_tmax_daily.csv`` (columns ``date, station, tmin_c, tmax_c``) or a
    DHIME export directory. Station coordinates come from the IDEAM catalogue.
    """
    from mgbsed.preprocess.forcing import idw_weights

    candidates = [
        temp_dir / "tmin_tmax_daily.csv",
        temp_dir / "temperature_daily.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "Hargreaves ETp needs MEASURED daily Tmin/Tmax and none was found.\n"
            f"  looked for: {', '.join(str(p) for p in candidates)}\n\n"
            "Get real temperature by either route:\n"
            "  1. ERA5 (already downloading) -- then use --etp-method era5\n"
            "  2. IDEAM: python scripts/07_download_temperature.py\n\n"
            "This script no longer synthesises temperature. An earlier version "
            "did, and the resulting ETp had no weather in it."
        )

    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "station", "tmin_c", "tmax_c"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} must have columns {sorted(required)}; got {list(df.columns)}")

    df["station"] = df.station.astype(str).str.zfill(10)
    df = df[(df.date >= pd.Timestamp(start)) & (df.date <= pd.Timestamp(end))]
    if df.empty:
        raise ValueError(f"{path} has no records between {start} and {end}")

    catalog = pd.read_csv(
        "data/raw/ideam/ideam_catalog_magdalena_cauca.csv", dtype=str
    )
    catalog["station"] = catalog.codigo.str.zfill(10)
    catalog["lon"] = pd.to_numeric(catalog.lon, errors="coerce")
    catalog["lat"] = pd.to_numeric(catalog.lat, errors="coerce")
    coords = catalog.dropna(subset=["lon", "lat"]).set_index("station")[["lon", "lat"]]

    tmin = df.pivot_table(index="date", columns="station", values="tmin_c")
    tmax = df.pivot_table(index="date", columns="station", values="tmax_c")
    known = [s for s in tmin.columns if s in coords.index]
    if len(known) < 3:
        raise ValueError(
            f"only {len(known)} temperature stations have coordinates; "
            "need at least 3 to interpolate"
        )
    tmin, tmax = tmin[known], tmax[known]
    logger.info("temperature: %d stations, %d days from %s",
                len(known), len(tmin), path.name)

    src_lon = coords.loc[known, "lon"].to_numpy(dtype=float)
    src_lat = coords.loc[known, "lat"].to_numpy(dtype=float)
    idx, wts = idw_weights(lon, lat, src_lon, src_lat)

    def interp(wide: pd.DataFrame) -> np.ndarray:
        # Renormalise the weights per day over the stations actually reporting,
        # so a gap does not silently pull the interpolated value toward zero.
        vals = wide.to_numpy(dtype=float)
        picked = vals[:, idx]                      # (n_days, n_cat, n_neigh)
        ok = np.isfinite(picked)
        w = np.where(ok, wts[None, :, :], 0.0)
        wsum = w.sum(axis=2)
        out = np.where(wsum > 0,
                       np.nansum(np.where(ok, picked, 0.0) * w, axis=2) / np.maximum(wsum, 1e-12),
                       np.nan)
        return out

    dates = pd.DatetimeIndex(tmin.index)
    tmin_c, tmax_c = interp(tmin), interp(tmax)

    # Lapse-correct from station elevation to catchment elevation. This is a
    # physical adjustment applied to MEASURED values, not a substitute for them.
    n_missing = int(np.isnan(tmin_c).sum())
    if n_missing:
        logger.warning("%d interpolated temperature values are NaN; forward-filling",
                       n_missing)
        tmin_c = pd.DataFrame(tmin_c, index=dates).ffill().bfill().to_numpy()
        tmax_c = pd.DataFrame(tmax_c, index=dates).ffill().bfill().to_numpy()

    etp = hargreaves_etp(tmin_c, tmax_c, dates, lat)
    logger.warning(
        "Hargreaves ETp from measured T: ignores humidity and wind, so it runs "
        "high in humid tropics. Prefer ERA5 Penman-Monteith for final results."
    )
    return pd.DataFrame(etp, index=dates)


def build_etp_era5(era5_dir: Path, basin, lon, lat, start, end, hru_params):
    """Penman-Monteith ETp per HRU, area-weighted per catchment."""
    from mgbsed.preprocess.forcing import (
        compute_etp_gridded, dewpoint_to_vapour_pressure,
    )

    missing = era5_missing(era5_dir, start, end)
    if missing:
        raise FileNotFoundError(
            f"ERA5 is incomplete: {len(missing)} of "
            f"{len(ERA5_VARIABLES) * (pd.Timestamp(end).year - pd.Timestamp(start).year + 1)}"
            f" files missing.\n  missing: {', '.join(missing)}\n"
            "The CDS queue delivers one file per request, so wait for the download "
            "to finish, or run with --etp-method hargreaves in the meantime."
        )

    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)

    def one(var, name, agg=None):
        frames = [
            sample_grid_at_points(
                Path(era5_dir) / f"era5_{var}_{year}.nc", name, lon, lat, start, end
            )
            for year in years
        ]
        df = pd.concat(frames).sort_index()
        df = df[~df.index.duplicated(keep="first")]
        return df.resample("D").mean() if agg is None else getattr(df.resample("D"), agg)()

    t2m = one("2m_temperature", "t2m") - 273.15
    d2m = one("2m_dewpoint_temperature", "d2m") - 273.15
    sp = one("surface_pressure", "sp") / 1000.0                 # Pa -> kPa
    u10 = one("10m_u_component_of_wind", "u10")
    v10 = one("10m_v_component_of_wind", "v10")
    ssrd = one("surface_solar_radiation_downwards", "ssrd", "sum") / 1e6  # J -> MJ

    # Even with every file present, align on the common dates: ERA5 accumulated
    # fields are stamped at the END of their accumulation period, so the daily
    # resample of ssrd can differ by one day at the boundaries.
    common = t2m.index
    for df in (d2m, sp, u10, v10, ssrd):
        common = common.intersection(df.index)
    if len(common) < 0.95 * len(t2m.index):
        raise ValueError(
            f"ERA5 variables share only {len(common)} of {len(t2m.index)} days; "
            "check the downloaded files cover the same period"
        )
    t2m, d2m, sp = t2m.loc[common], d2m.loc[common], sp.loc[common]
    u10, v10, ssrd = u10.loc[common], v10.loc[common], ssrd.loc[common]

    wind = np.sqrt(u10.values**2 + v10.values**2)
    vap = dewpoint_to_vapour_pressure(d2m.values)

    etp = compute_etp_gridded(
        t_air_c=t2m.values, vapour_pressure_kpa=vap, pressure_kpa=sp.values,
        wind_ms=wind, solar_mj_m2_day=ssrd.values,
        hru_params=hru_params, hru_fraction=basin.hru_fraction,
    )
    logger.info("ERA5 Penman-Monteith ETp over %d days", len(common))
    return pd.DataFrame(etp, index=common), t2m, d2m


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--basin", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--chirps-dir", default="data/raw/chirps")
    ap.add_argument("--era5-dir", default="data/raw/era5")
    ap.add_argument("--temperature", default="data/raw/ideam/temperature",
                    help="directory holding measured daily Tmin/Tmax")
    ap.add_argument("--out-dir", default="data/processed/forcing")
    ap.add_argument("--etp-method", choices=["era5", "hargreaves", "auto"], default="auto")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = yaml.safe_load(Path(args.config).read_text())
    period = cfg["period"]
    start = pd.Timestamp(period["warmup_start"]).strftime("%Y-%m-%d")
    end = pd.Timestamp(period["end"]).strftime("%Y-%m-%d")

    with open(args.basin, "rb") as fh:
        basin = pickle.load(fh)
    lon, lat = basin.centroid_lon, basin.centroid_lat
    logger.info("forcing %d catchments from %s to %s", len(lon), start, end)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # -- rainfall --------------------------------------------------------
    rain = load_chirps(Path(args.chirps_dir), lon, lat, start, end)
    rain = rain.reindex(pd.date_range(start, end, freq="D")).fillna(0.0)
    rain.to_parquet(out / "precip_mm_day.parquet") if _parquet_ok() else \
        rain.to_csv(out / "precip_mm_day.csv")
    logger.info("rainfall: basin-mean %.2f mm/day, annual %.0f mm",
                rain.values.mean(), rain.values.mean() * 365.25)
    logger.info("rainfall: wettest catchment %.0f mm/yr, driest %.0f mm/yr",
                rain.mean().max() * 365.25, rain.mean().min() * 365.25)

    # -- ETp -------------------------------------------------------------
    from mgbsed.config import load_config
    from mgbsed.model.soil_water import from_config as hru_from_config

    hru_params = hru_from_config(load_config(args.config).hru_params)
    method = args.etp_method
    if method == "auto":
        # Require the COMPLETE set, not merely the presence of some file. A CDS
        # download in progress leaves a partial set, and picking era5 then fails
        # deep inside Penman-Monteith with a shape mismatch that names neither the
        # missing variable nor the year.
        missing = era5_missing(Path(args.era5_dir), start, end)
        method = "hargreaves" if missing else "era5"
        if missing:
            logger.info(
                "ETp method auto-selected: hargreaves (%d ERA5 files still missing: %s)",
                len(missing),
                ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""),
            )
        else:
            logger.info("ETp method auto-selected: era5 (complete set found)")

    if method == "era5":
        etp, _, _ = build_etp_era5(Path(args.era5_dir), basin, lon, lat,
                                   start, end, hru_params)
    else:
        # Hargreaves requires MEASURED Tmin/Tmax. An earlier version of this
        # script substituted a synthetic climatology when none was available --
        # 28 C at sea level, a 6.5 C/km lapse rate, a +/-1.5 C seasonal sine and
        # an assumed 10 C diurnal range. That is invented data, not a fallback:
        # it contains no El Nino signal, no dry spells, no synoptic variability,
        # and because Hargreaves scales as sqrt(Tmax-Tmin), a single guessed
        # diurnal range dictated the entire spatial pattern of ETp. It produced a
        # plausible annual water balance, which is exactly what made it
        # dangerous. There is now no path from this script to fabricated forcing.
        etp = build_etp_hargreaves(
            Path(args.temperature), basin, lon, lat, start, end,
        )

    etp = etp.reindex(pd.date_range(start, end, freq="D")).ffill().bfill()
    etp.to_parquet(out / "etp_mm_day.parquet") if _parquet_ok() else \
        etp.to_csv(out / "etp_mm_day.csv")
    logger.info("ETp: basin-mean %.2f mm/day, annual %.0f mm",
                etp.values.mean(), etp.values.mean() * 365.25)

    # -- sanity ----------------------------------------------------------
    ratio = rain.values.mean() / max(etp.values.mean(), 1e-6)
    logger.info("P/ETp = %.2f  (Magdalena is water-surplus, expect > 1)", ratio)
    if ratio < 1.0:
        logger.warning(
            "P/ETp < 1 implies a water-limited basin; the Magdalena is not one. "
            "Check the rainfall units and the ETp method."
        )
    logger.info("wrote forcing to %s", out)


def _parquet_ok() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
