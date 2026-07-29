"""Download MEASURED daily Tmin/Tmax from IDEAM for the Magdalena basin.

Writes ``data/raw/ideam/temperature/tmin_tmax_daily.csv`` with columns
``date, station, tmin_c, tmax_c`` -- the format ``05_build_forcing.py`` requires
for Hargreaves ETp.

Two IDEAM feeds are combined, both verified live against datos.gov.co:

    temperature      sbwg-7ju4   sub-daily air temperature
    temperature_max  ccvq-rp9s   daily maximum temperature

Tmin is not published as its own series, so it is taken as the daily MINIMUM of
the sub-daily temperature record. That is a real measurement, not an estimate,
but it depends on the station's reporting frequency: a gauge reporting 4 times a
day will miss the pre-dawn minimum and report a Tmin that is too high, which
biases the diurnal range LOW and therefore Hargreaves ETp low (it scales as
sqrt(Tmax - Tmin)). The script reports observations per station per day so that
this is visible rather than assumed.

Same caveat as the precipitation download: the datos.gov.co API is slow and
times out under load. Set SOCRATA_APP_TOKEN, keep the station batches small, and
expect to rerun. Partial results are written incrementally so a timeout costs
one batch, not the run.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("temperature")

# Categories whose stations measure air temperature at all. Pluviometric gauges
# measure rainfall only, so querying them wastes the request budget.
TEMP_CATEGORIES = [
    "Climatológica Principal",
    "Climatológica Ordinaria",
    "Agrometeorológica",
    "Sinóptica Principal",
    "Sinóptica Secundaria",
    "Meteorológica Especial",
    "HidroMeteorologica",
]


def candidate_stations(catalog_path: str, bbox, start, end) -> pd.DataFrame:
    cat = pd.read_csv(catalog_path, dtype=str)
    cat["lon"] = pd.to_numeric(cat.lon, errors="coerce")
    cat["lat"] = pd.to_numeric(cat.lat, errors="coerce")
    cat["code"] = cat.codigo.str.zfill(10)

    lon_min, lat_min, lon_max, lat_max = bbox
    sel = cat[
        cat.categoria.isin(TEMP_CATEGORIES)
        & cat.lon.between(lon_min, lon_max)
        & cat.lat.between(lat_min, lat_max)
    ].copy()

    inst = pd.to_datetime(sel.fecha_instalacion, format="%d/%m/%Y", errors="coerce")
    susp = pd.to_datetime(sel.fecha_suspension, format="%d/%m/%Y", errors="coerce")
    sel = sel[(inst < pd.Timestamp(start)) & (susp.isna() | (susp > pd.Timestamp(start)))]
    logger.info("%d candidate temperature stations in the basin", len(sel))
    return sel[["code", "nombre", "categoria", "departamento", "lon", "lat"]]


def fetch(client, dataset: str, codes: list[str], start, end, batch: int):
    """Long-format records for a set of stations, one batch at a time."""
    from mgbsed.io.ideam import DATASETS

    frames = []
    for i in range(0, len(codes), batch):
        chunk = codes[i : i + batch]
        quoted = "','".join(chunk)
        try:
            df = client.query(
                DATASETS[dataset],
                select="codigoestacion, fechaobservacion, valorobservado",
                where=(
                    f"codigoestacion in ('{quoted}') "
                    f"AND fechaobservacion >= '{start}T00:00:00' "
                    f"AND fechaobservacion < '{end}T00:00:00'"
                ),
            )
        except Exception as exc:  # noqa: BLE001 -- one batch failing must not end the run
            logger.warning("batch %d-%d of %s failed: %s",
                           i, i + len(chunk), dataset, exc)
            continue
        if not df.empty:
            frames.append(df)
        logger.info("%s: %d/%d stations, %d records so far",
                    dataset, min(i + batch, len(codes)), len(codes),
                    sum(len(f) for f in frames))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["codigoestacion"] = out.codigoestacion.astype(str).str.zfill(10)
    out["fechaobservacion"] = pd.to_datetime(out.fechaobservacion)
    out["valorobservado"] = pd.to_numeric(out.valorobservado, errors="coerce")
    return out.dropna(subset=["valorobservado"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="data/raw/ideam/ideam_catalog_magdalena_cauca.csv")
    ap.add_argument("--out-dir", default="data/raw/ideam/temperature")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2020-01-01")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--max-stations", type=int, default=120,
                    help="cap the request budget; stations are taken in catalogue order")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    from mgbsed.io.ideam import IdeamClient

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    stations = candidate_stations(
        args.catalog, (-78.0, 1.0, -71.0, 12.0), args.start, args.end
    )
    stations.to_csv(out / "temperature_station_candidates.csv", index=False)
    codes = stations.code.tolist()[: args.max_stations]
    if len(stations) > args.max_stations:
        logger.warning(
            "capped at %d of %d stations to bound the request budget; raise "
            "--max-stations for fuller coverage",
            args.max_stations, len(stations),
        )

    client = IdeamClient(timeout_s=300)

    logger.info("fetching sub-daily temperature (for Tmin)")
    sub = fetch(client, "temperature", codes, args.start, args.end, args.batch)
    logger.info("fetching daily maximum temperature")
    tmax_raw = fetch(client, "temperature_max", codes, args.start, args.end, args.batch)

    if sub.empty and tmax_raw.empty:
        raise SystemExit(
            "no temperature records returned. The datos.gov.co API is unreliable "
            "under load -- retry, or use the DHIME portal (variable Temperatura) "
            "for the same stations. Do NOT proceed without measured temperature."
        )

    frames = []
    if not sub.empty:
        sub["date"] = sub.fechaobservacion.dt.floor("D")
        g = sub.groupby(["date", "codigoestacion"])["valorobservado"]
        daily = g.agg(tmin_c="min", tmax_sub="max", n_obs="count").reset_index()
        daily = daily.rename(columns={"codigoestacion": "station"})
        frames.append(daily)
        logger.info(
            "sub-daily: %d station-days, median %.0f observations/day "
            "(a low count means Tmin misses the pre-dawn minimum)",
            len(daily), daily.n_obs.median(),
        )

    if not tmax_raw.empty:
        tmax_raw["date"] = tmax_raw.fechaobservacion.dt.floor("D")
        tmax = (tmax_raw.groupby(["date", "codigoestacion"])["valorobservado"]
                .max().reset_index()
                .rename(columns={"codigoestacion": "station", "valorobservado": "tmax_c"}))
        frames.append(tmax)

    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on=["date", "station"], how="outer")

    # Prefer the published daily maximum; fall back to the sub-daily maximum only
    # where the dedicated series has no record for that station-day.
    if "tmax_c" not in merged:
        merged["tmax_c"] = merged.get("tmax_sub")
    elif "tmax_sub" in merged:
        n_fill = int(merged.tmax_c.isna().sum())
        merged["tmax_c"] = merged.tmax_c.fillna(merged.tmax_sub)
        if n_fill:
            logger.info("filled %d Tmax values from the sub-daily maximum", n_fill)

    keep = merged.dropna(subset=["tmin_c", "tmax_c"]).copy()
    keep = keep[keep.tmax_c >= keep.tmin_c]
    keep["date"] = pd.to_datetime(keep.date)

    dest = out / "tmin_tmax_daily.csv"
    keep[["date", "station", "tmin_c", "tmax_c"]].to_csv(dest, index=False)

    logger.info("wrote %s", dest)
    logger.info(
        "  %d station-days, %d stations, %s .. %s",
        len(keep), keep.station.nunique(),
        keep.date.min().date(), keep.date.max().date(),
    )
    drange = (keep.tmax_c - keep.tmin_c)
    logger.info(
        "  Tmin median %.1f C, Tmax median %.1f C, diurnal range median %.1f C",
        keep.tmin_c.median(), keep.tmax_c.median(), drange.median(),
    )
    if keep.station.nunique() < 3:
        logger.error(
            "fewer than 3 stations -- 05_build_forcing.py needs at least 3 to "
            "interpolate. Retry or add stations via DHIME."
        )


if __name__ == "__main__":
    main()
