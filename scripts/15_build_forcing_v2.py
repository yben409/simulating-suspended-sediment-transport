"""Per-catchment daily rainfall and ETp from the data_Final sources.

Replaces 05_build_forcing.py, which read my own CHIRPS + ERA5 single-levels.
This reads the better sources the collaborators assembled:

    rainfall  IDEAM conventional gauges, 294 stations, 686,752 station-days,
              2008-2018, interpolated to catchments by IDW
    ETp       ERA5-Land (9 km) -> Penman-Monteith per HRU, area-weighted

Two things about ERA5-Land that will bite if ignored
----------------------------------------------------
``tp`` and ``ssrd`` are ACCUMULATED FROM 00 UTC each day, not per-hour values, so
the daily total is the 23:00 value, NOT the sum of the hourly fields. Summing
them inflates the total by roughly 12x. (Only ETp uses ssrd here -- rainfall
comes from the gauges -- but the same trap applies if tp is ever used.)

The basin and east-strip files are ADJACENT, not overlapping: basin runs to
-72.90, strip from -72.80, one 0.1 deg cell apart. They concatenate cleanly along
longitude; an overlap-aware merge would be wrong.

Gauge rainfall vs CHIRPS
------------------------
The gauges average 2,492 mm/yr against CHIRPS's 1,955, but that is not a
contradiction: the gauge figure is an unweighted mean over stations, and stations
sit in valleys where it rains more. After IDW onto catchments the comparison
becomes area-weighted and meaningful -- the script reports it so the two can be
checked against each other rather than assumed consistent.
"""
from __future__ import annotations

import argparse
import logging
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("forcing2")

ERA5L_VARS = ("tp", "t2m", "d2m", "ssrd", "u10", "v10", "sp")
ACCUMULATED = ("tp", "ssrd")


# ---------------------------------------------------------------------------
# rainfall from gauges
# ---------------------------------------------------------------------------

def load_gauge_precip(daily_csv: Path, inventory_csv: Path, start, end,
                      min_density: float = 0.8):
    """(wide daily frame [date x station], station lon, lat) for USABLE gauges.

    ``min_density`` drops gauges that report on fewer than that fraction of days,
    and it is not a tidiness filter -- it removes a bias large enough to break the
    water balance. Mean rainfall in these records scales inversely with reporting
    density:

        reports >90% of days   ->  4.5 mm/day,  63% of days are zero
        reports 50-90%         ->  6.9 mm/day,  32% zero
        reports <50%           -> 13.0 mm/day,  24% zero

    A 2.9x spread in rainfall as a function of how often the observer wrote
    something down is not geography. The sparse records are multi-day
    accumulations logged on one date, or they omit dry days entirely -- their
    near-absent zeros give it away. Averaging them in raises basin rainfall to
    2,420 mm/yr against a published ~2,050, which forced actual ET (1,659 mm/yr)
    above potential ET (1,239) and inflated simulated discharge at Calamar by 1.7x.
    """
    inv = pd.read_csv(inventory_csv)
    inv["code"] = inv.code.astype(str).str.zfill(10)
    inv = inv.dropna(subset=["lon", "lat"]).set_index("code")

    d = pd.read_csv(daily_csv, parse_dates=["date"])
    d["code"] = d.code.astype(str).str.zfill(10)
    d = d[(d.date >= pd.Timestamp(start)) & (d.date <= pd.Timestamp(end))]

    known = d.code.isin(inv.index)
    if not known.all():
        logger.warning("%d records from %d gauges have no coordinates; dropped",
                       (~known).sum(), d.loc[~known, "code"].nunique())
        d = d[known]

    wide = d.pivot_table(index="date", columns="code", values="precip_mm", aggfunc="mean")
    n_days = len(pd.date_range(start, end, freq="D"))
    density = wide.notna().sum() / n_days
    keep = density[density >= min_density].index
    dropped = wide.columns.difference(keep)
    if len(dropped):
        logger.info(
            "dropped %d of %d gauges reporting <%.0f%% of days "
            "(their mean %.1f mm/day vs %.1f for the kept ones -- accumulation bias)",
            len(dropped), wide.shape[1], 100 * min_density,
            wide[dropped].stack().mean(), wide[keep].stack().mean(),
        )
    wide = wide[keep]
    codes = list(wide.columns)
    if len(codes) < 20:
        raise SystemExit(
            f"only {len(codes)} gauges pass the {min_density:.0%} density filter; "
            "lower --min-gauge-density, but expect a wet bias"
        )
    logger.info("gauges: %d usable stations, %d days, %.1f%% of station-days present",
                len(codes), len(wide), 100 * wide.notna().mean().mean())
    return wide, inv.loc[codes, "lon"].to_numpy(float), inv.loc[codes, "lat"].to_numpy(float)


def idw_precip(wide: pd.DataFrame, src_lon, src_lat, dst_lon, dst_lat,
               power=2.0, max_stations=8, max_distance_km=150.0) -> pd.DataFrame:
    """IDW gauge rainfall onto catchment centroids, renormalising for gaps.

    Weights are recomputed per day over the gauges actually reporting. Without
    that, a missing gauge would contribute zero rainfall rather than being
    excluded, biasing every catchment near it dry -- and IDEAM gaps are blanks,
    which is exactly this case.
    """
    from mgbsed.preprocess.forcing import idw_weights

    idx, wts = idw_weights(dst_lon, dst_lat, src_lon, src_lat,
                           power=power, max_stations=max_stations,
                           max_distance_km=max_distance_km)
    vals = wide.to_numpy(float)                 # (n_days, n_gauges)
    picked = vals[:, idx]                       # (n_days, n_cat, n_neigh)
    ok = np.isfinite(picked)
    w = np.where(ok, wts[None, :, :], 0.0)
    wsum = w.sum(axis=2)
    out = np.where(wsum > 0,
                   np.nansum(np.where(ok, picked, 0.0) * w, axis=2) / np.maximum(wsum, 1e-12),
                   np.nan)

    orphan = int((wsum == 0).sum())
    if orphan:
        logger.warning("%d catchment-days had no gauge within %.0f km; filled by "
                       "time interpolation", orphan, max_distance_km)
    df = pd.DataFrame(out, index=wide.index)
    return df.interpolate(limit_direction="both").fillna(0.0)



# ---------------------------------------------------------------------------
# gauge-CHIRPS merge
# ---------------------------------------------------------------------------

def load_chirps_at_points(chirps_dir: Path, lon, lat, start, end) -> pd.DataFrame:
    """Daily CHIRPS sampled at arbitrary points (date x point), NaN outside data."""
    import xarray as xr

    frames = []
    for f in sorted(Path(chirps_dir).glob("chirps_basin_*.nc")):
        year = int(f.stem.split("_")[-1])
        if not (pd.Timestamp(start).year <= year <= pd.Timestamp(end).year):
            continue
        ds = xr.open_dataset(f)
        sel = ds.precip.sel(
            longitude=xr.DataArray(np.asarray(lon), dims="pt"),
            latitude=xr.DataArray(np.asarray(lat), dims="pt"),
            method="nearest",
        )
        frames.append(pd.DataFrame(np.asarray(sel.transpose("time", "pt")),
                                   index=pd.to_datetime(ds.time.values)))
        ds.close()
    out = pd.concat(frames).sort_index()
    return out.loc[(out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))]


def merge_gauge_chirps(wide: pd.DataFrame, glon, glat, dst_lon, dst_lat,
                       chirps_dir: Path, start, end,
                       ratio_bounds=(0.25, 4.0)) -> pd.DataFrame:
    """Bias-correct CHIRPS with the gauges (conditional-merging style).

    CHIRPS supplies the spatial pattern -- it has no gaps and resolves the
    orography that valley gauges cannot -- while the gauges supply local truth.
    Per calendar month and gauge, the ratio (gauge total / CHIRPS total over the
    gauge's REPORTING days only) says how far CHIRPS is off there; the log-ratio
    is IDW-interpolated to catchments and applied multiplicatively.

    Ratios are clipped to ``ratio_bounds``: a gauge that disagrees with CHIRPS by
    more than 4x in a month is more likely a bad record than a real bias, and one
    such station would otherwise imprint a bullseye on every month it reports.

    Compared with plain IDW of the gauges this fixes the two known failures:
    the ~15%% wet bias (valley gauges smeared over dry highlands) and the 68,711
    catchment-days with no gauge within range.
    """
    from mgbsed.preprocess.forcing import idw_weights

    ch_g = load_chirps_at_points(chirps_dir, glon, glat, start, end)
    ch_g.columns = wide.columns[: ch_g.shape[1]] if False else ch_g.columns
    ch_c = load_chirps_at_points(chirps_dir, dst_lon, dst_lat, start, end)

    common = wide.index.intersection(ch_g.index)
    wide = wide.loc[common]
    ch_g = ch_g.loc[common]
    ch_c = ch_c.loc[common]

    # monthly log-ratio per gauge, over days the gauge actually reported
    per = common.to_period("M")
    gv, cv = wide.to_numpy(float), ch_g.to_numpy(float)
    ok = np.isfinite(gv) & np.isfinite(cv)
    months = per.unique()
    n_g = gv.shape[1]
    log_ratio = np.full((len(months), n_g), np.nan)
    for i, m in enumerate(months):
        rows = per == m
        g_sum = np.where(ok[rows], gv[rows], 0).sum(axis=0)
        c_sum = np.where(ok[rows], cv[rows], 0).sum(axis=0)
        enough = ok[rows].sum(axis=0) >= 10          # >=10 shared days that month
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.clip(g_sum / np.maximum(c_sum, 1e-9), *ratio_bounds)
        log_ratio[i] = np.where(enough & (c_sum > 1.0), np.log(r), np.nan)

    # IDW the log-ratio field to catchments, month by month
    idx, wts = idw_weights(np.asarray(dst_lon), np.asarray(dst_lat),
                           np.asarray(glon), np.asarray(glat),
                           max_stations=8, max_distance_km=300.0)
    picked = log_ratio[:, idx]                      # (n_months, n_cat, k)
    okr = np.isfinite(picked)
    w = np.where(okr, wts[None, :, :], 0.0)
    wsum = w.sum(axis=2)
    fac_m = np.where(wsum > 0,
                     np.exp(np.nansum(np.where(okr, picked, 0.0) * w, axis=2)
                            / np.maximum(wsum, 1e-12)),
                     1.0)                            # no info -> trust CHIRPS as-is

    month_of_day = np.searchsorted(
        np.array([m.ordinal for m in months]), per.map(lambda x: x.ordinal))
    factor_daily = fac_m[month_of_day]              # (n_days, n_cat)

    merged = ch_c.to_numpy(float) * factor_daily
    out = pd.DataFrame(merged, index=common)
    # coastal centroids where CHIRPS itself is NaN: fill from neighbours in time
    out = out.interpolate(limit_direction="both", axis=0)
    n_nan = int(out.isna().to_numpy().sum())
    if n_nan:
        logger.warning("%d merged values still NaN; set to 0", n_nan)
        out = out.fillna(0.0)
    logger.info("merge: monthly correction factor median %.2f (IQR %.2f-%.2f)",
                np.nanmedian(fac_m), np.nanpercentile(fac_m, 25),
                np.nanpercentile(fac_m, 75))
    return out


# ---------------------------------------------------------------------------
# ERA5-Land
# ---------------------------------------------------------------------------

def era5land_index(basin_dir: Path, strip_dir: Path) -> pd.DataFrame:
    rows = []
    for d, dom in ((basin_dir, "basin"), (strip_dir, "strip")):
        for f in sorted(Path(d).glob("*.nc")):
            m = re.search(r"_((?:19|20)\d\d)_M(\d\d)\.nc$", f.name)
            if m:
                rows.append(dict(path=f, domain=dom,
                                 year=int(m.group(1)), month=int(m.group(2))))
    return pd.DataFrame(rows)


def daily_from_month(path: Path, lon, lat) -> dict[str, pd.DataFrame]:
    """Sample one monthly ERA5-Land file at catchment centroids, aggregate to daily."""
    import xarray as xr

    ds = xr.open_dataset(path)
    tn = "valid_time" if "valid_time" in ds.coords else "time"
    if "expver" in ds.dims:
        ds = ds.isel(expver=0, drop=True)
    if "number" in ds.dims:
        ds = ds.isel(number=0, drop=True)

    sel = ds.sel(longitude=xr.DataArray(lon, dims="reach"),
                 latitude=xr.DataArray(lat, dims="reach"), method="nearest")
    time = pd.to_datetime(sel[tn].values)
    out = {}
    for v in ERA5L_VARS:
        if v not in sel:
            continue
        arr = pd.DataFrame(np.asarray(sel[v].transpose(tn, "reach")), index=time)
        if v in ACCUMULATED:
            # Accumulated from 00 UTC: the day's total is the LAST hour, not the
            # sum. Summing would multiply the true value by ~12.
            out[v] = arr.resample("D").last()
        else:
            out[v] = arr.resample("D").mean()
    ds.close()
    return out


def build_etp(index: pd.DataFrame, basin, lon, lat, hru_params, start, end):
    from mgbsed.preprocess.forcing import compute_etp_gridded, dewpoint_to_vapour_pressure

    months = sorted({(r.year, r.month) for r in index.itertuples()})
    want = pd.period_range(start, end, freq="M")
    missing = [(p.year, p.month) for p in want if (p.year, p.month) not in months]
    if missing:
        raise SystemExit(
            f"ERA5-Land is missing {len(missing)} month(s), e.g. {missing[:6]}.\n"
            "Download them, or narrow the period. 2008 and 2018 are absent from "
            "data_Final entirely."
        )

    per_var: dict[str, list[pd.DataFrame]] = {}
    for (y, mo) in months:
        if not (pd.Timestamp(start) <= pd.Timestamp(y, mo, 1) <= pd.Timestamp(end)):
            continue
        # basin and strip are adjacent in longitude; each centroid is nearest to
        # exactly one domain, so take basin where it exists and strip elsewhere.
        parts = index[(index.year == y) & (index.month == mo)]
        chunk = None
        for dom in ("basin", "strip"):
            p = parts[parts.domain == dom]
            if not len(p):
                continue
            got = daily_from_month(p.path.iloc[0], lon, lat)
            chunk = got if chunk is None else chunk
        if chunk is None:
            continue
        for v, df in chunk.items():
            per_var.setdefault(v, []).append(df)
        logger.info("  ERA5-Land %d-%02d", y, mo)

    stacked = {v: pd.concat(fs).sort_index() for v, fs in per_var.items()}
    common = None
    for df in stacked.values():
        common = df.index if common is None else common.intersection(df.index)

    t2m = stacked["t2m"].loc[common] - 273.15
    d2m = stacked["d2m"].loc[common] - 273.15
    sp = stacked["sp"].loc[common] / 1000.0
    wind = np.sqrt(stacked["u10"].loc[common].values ** 2
                   + stacked["v10"].loc[common].values ** 2)
    ssrd = stacked["ssrd"].loc[common] / 1e6

    etp = compute_etp_gridded(
        t_air_c=t2m.values,
        vapour_pressure_kpa=dewpoint_to_vapour_pressure(d2m.values),
        pressure_kpa=sp.values, wind_ms=wind, solar_mj_m2_day=ssrd.values,
        hru_params=hru_params, hru_fraction=basin.hru_fraction,
    )
    return pd.DataFrame(etp, index=common)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--basin", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--precip-daily",
                    default="data_Final/05_precipitation/processed/precip_gauges_daily.csv")
    ap.add_argument("--precip-inventory",
                    default="data_Final/05_precipitation/processed/precip_gauges_inventory.csv")
    ap.add_argument("--chirps-dir", default="data_chirps")
    ap.add_argument("--min-gauge-density", type=float, default=0.8,
                    help="drop gauges reporting fewer than this fraction of days; "
                         "sparse records are multi-day accumulations and bias rain high")
    ap.add_argument("--precip-method", choices=["merge", "idw"], default="merge",
                    help="merge = CHIRPS bias-corrected by gauges (preferred); "
                         "idw = plain gauge interpolation (valley-biased)")
    ap.add_argument("--era5land-basin", default="data_Final/01_climate/era5land_basin")
    ap.add_argument("--era5land-strip", default="data_Final/01_climate/era5land_east_strip")
    ap.add_argument("--out-dir", default="data/processed/forcing")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    import yaml

    from mgbsed.config import load_config
    from mgbsed.model.soil_water import from_config as hru_from_config

    period = yaml.safe_load(Path(args.config).read_text())["period"]
    start = args.start or pd.Timestamp(period["warmup_start"]).strftime("%Y-%m-%d")
    end = args.end or pd.Timestamp(period["end"]).strftime("%Y-%m-%d")

    with open(args.basin, "rb") as fh:
        basin = pickle.load(fh)
    lon, lat = basin.centroid_lon, basin.centroid_lat
    hru_params = hru_from_config(load_config(args.config).hru_params)
    logger.info("%d catchments, %s .. %s", len(lon), start, end)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # -- rainfall --------------------------------------------------------
    wide, glon, glat = load_gauge_precip(Path(args.precip_daily),
                                         Path(args.precip_inventory), start, end,
                                         min_density=args.min_gauge_density)
    if args.precip_method == "merge" and any(Path(args.chirps_dir).glob("chirps_basin_*.nc")):
        logger.info("rainfall method: gauge-CHIRPS merge")
        rain = merge_gauge_chirps(wide, glon, glat, lon, lat,
                                  Path(args.chirps_dir), start, end)
    else:
        if args.precip_method == "merge":
            logger.warning("no CHIRPS files in %s -- falling back to plain IDW",
                           args.chirps_dir)
        logger.info("rainfall method: plain gauge IDW")
        rain = idw_precip(wide, glon, glat, lon, lat)
    rain = rain.reindex(pd.date_range(start, end, freq="D")).fillna(0.0)
    rain.to_parquet(out / "precip_mm_day.parquet")

    area = basin.network.area_m2
    aw = float((rain.values * area).sum() / area.sum() / len(rain) * 365.25)
    logger.info("rainfall: area-weighted %.0f mm/yr | gauge mean %.0f mm/yr",
                aw, wide.stack().mean() * 365.25)
    logger.info("rainfall: wettest catchment %.0f, driest %.0f mm/yr",
                rain.mean().max() * 365.25, rain.mean().min() * 365.25)

    # -- ETp -------------------------------------------------------------
    index = era5land_index(Path(args.era5land_basin), Path(args.era5land_strip))
    logger.info("ERA5-Land: %d files (%d basin, %d strip)",
                len(index), (index.domain == "basin").sum(), (index.domain == "strip").sum())
    etp = build_etp(index, basin, lon, lat, hru_params, start, end)
    etp = etp.reindex(pd.date_range(start, end, freq="D")).ffill().bfill()
    etp.to_parquet(out / "etp_mm_day.parquet")

    etp_aw = float((etp.values * area).sum() / area.sum() / len(etp) * 365.25)
    logger.info("ETp: area-weighted %.0f mm/yr", etp_aw)
    logger.info("P/ETp = %.2f  (the Magdalena is water-surplus; expect > 1)", aw / max(etp_aw, 1e-9))
    if aw / max(etp_aw, 1e-9) < 1.0:
        logger.warning("P/ETp < 1 implies a water-limited basin. Check the units "
                       "and the ssrd accumulation handling.")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
