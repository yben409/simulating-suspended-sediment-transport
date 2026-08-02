"""Download IDEAM precipitation from the Socrata API, resumably.

Replaces scripts/02_download_precip.py, which failed on a 2,689-gauge run. Three
things went wrong there and are fixed here:

  * batches of 50 stations exceeded the server's patience -- one station per
    request now, so a timeout costs one station instead of fifty
  * nothing was written until every station finished, so a crash lost the lot --
    each station is written to its own Parquet/CSV the moment it arrives
  * no resume -- rerunning restarted from zero. Now finished stations are skipped,
    so you can kill this at any time and rerun

Sub-daily records are kept as well as daily totals. That is the point of using
IDEAM over CHIRPS: CHIRPS is daily-only, while these gauges report roughly every
10 minutes, which is what lets alpha_tc (the fraction of daily rain falling
within the time of concentration) be measured rather than assumed at 0.5. MUSLE
takes q_peak from that fraction, and erosion scales as (Qsur*q_peak*A)^beta, so
it feeds straight into the sediment estimate.

Usage
-----
    export SOCRATA_APP_TOKEN=...
    python scripts/12_download_ideam_precip.py --status
    python scripts/12_download_ideam_precip.py --max-stations 50
    python scripts/12_download_ideam_precip.py            # everything, resumable
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import pandas as pd

logger = logging.getLogger("ideam_precip")


# Exactly as spelled in the IDEAM catalogue -- note "Bogotá", "Boyacá" and
# "Norte De Santander" (capital D). A near-miss silently yields zero stations.
DEPARTMENT_SETS = {
    "yours": [
        "Cundinamarca", "Huila", "Cesar", "Boyacá", "Bogotá",
        "Magdalena", "Atlantico", "La Guajira", "Norte De Santander",
    ],
}


def load_candidates(path: str, catalog: str, bbox,
                    departments: list[str] | None = None) -> pd.DataFrame:
    """Rain-measuring stations inside the basin box, optionally by department."""
    RAIN = [
        "Pluviométrica", "Pluviográfica", "Climatológica Ordinaria",
        "Climatológica Principal", "Agrometeorológica", "Sinóptica Principal",
        "Sinóptica Secundaria", "HidroMeteorologica", "Meteorológica Especial",
    ]
    cat = pd.read_csv(catalog, dtype=str)
    cat["lon"] = pd.to_numeric(cat.lon, errors="coerce")
    cat["lat"] = pd.to_numeric(cat.lat, errors="coerce")
    cat["code"] = cat.codigo.str.zfill(10)
    lon_min, lat_min, lon_max, lat_max = bbox
    sel = cat[
        cat.categoria.isin(RAIN)
        & cat.lon.between(lon_min, lon_max)
        & cat.lat.between(lat_min, lat_max)
    ]
    if departments:
        known = set(cat.departamento.dropna().unique())
        unknown = [d for d in departments if d not in known]
        if unknown:
            raise ValueError(
                f"department(s) not in the catalogue: {unknown}. "
                f"Spelling must match exactly, accents included."
            )
        sel = sel[sel.departamento.isin(departments)]

    out = sel[["code", "nombre", "categoria", "departamento", "lon", "lat"]].copy()
    out.to_csv(path, index=False)
    logger.info("%d candidate gauges across %d department(s)",
                len(out), out.departamento.nunique())
    return out


def discover_reporting_stations(client, start: str, end: str,
                                sample_days: int = 3) -> set[str]:
    """Which stations actually publish to this feed.

    Necessary because dataset s54a-sgyg is a LIVE TELEMETRY feed from automatic
    stations, not IDEAM's historical archive: a 3-day sample in 2015 returned 112
    stations nationwide, against 2,689 rain gauges in the basin catalogue. Probing
    the catalogue station-by-station therefore spends hours to find ~2% hits.
    One grouped count over a few days gives the whole list up front.

    DHIME is the archive; if you need the full network, that is the source.
    """
    from mgbsed.io.ideam import DATASETS

    mid = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
    a = mid.strftime("%Y-%m-%d")
    b = (mid + pd.Timedelta(days=sample_days)).strftime("%Y-%m-%d")
    rows = client._get(DATASETS["precipitation"], {
        "$select": "codigoestacion, count(valorobservado) as n",
        "$where": f"fechaobservacion >= '{a}T00:00:00' AND fechaobservacion < '{b}T00:00:00'",
        "$group": "codigoestacion",
        "$limit": 50000,
    })
    return {str(r["codigoestacion"]).zfill(10) for r in rows}


def station_path(dest: Path, code: str) -> Path:
    return dest / f"precip_{code}.parquet"


def fetch_station(client, code: str, start: str, end: str) -> pd.DataFrame:
    from mgbsed.io.ideam import DATASETS

    return client.query(
        DATASETS["precipitation"],
        select="fechaobservacion, valorobservado",
        where=(
            f"codigoestacion = '{code}' "
            f"AND fechaobservacion >= '{start}T00:00:00' "
            f"AND fechaobservacion < '{end}T00:00:00'"
        ),
        order="fechaobservacion",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="data/raw/ideam/ideam_catalog_magdalena_cauca.csv")
    ap.add_argument("--candidates", default="data/raw/ideam/precip_gauge_candidates.csv")
    ap.add_argument("--dest-dir", default="data/raw/ideam/precip")
    ap.add_argument("--start", default="2008-01-01")
    ap.add_argument("--end", default="2019-01-01")
    ap.add_argument("--max-stations", type=int, default=None,
                    help="stop after N NEW stations; use a small number to test")
    ap.add_argument("--pause", type=float, default=0.5,
                    help="seconds between stations; raise if throttled")
    ap.add_argument("--departments", nargs="+", default=None,
                    help="catalogue department names; or the preset 'yours'")
    ap.add_argument("--no-discover", action="store_true",
                    help="probe every catalogue station instead of only those "
                         "known to publish to the feed (slow: ~2%% hit rate)")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    dest = Path(args.dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    depts = args.departments
    if depts == ["yours"]:
        depts = DEPARTMENT_SETS["yours"]
    # A department filter changes which gauges are candidates, so it must not
    # reuse a candidate file built for a different selection.
    cand_path = args.candidates
    if depts:
        cand_path = str(Path(args.candidates).with_name("precip_gauge_candidates_subset.csv"))
        Path(cand_path).unlink(missing_ok=True)
    cand = load_candidates(cand_path, args.catalog, (-78.0, 1.0, -71.0, 12.0), depts)

    done = {p.stem.replace("precip_", "") for p in dest.glob("precip_*.parquet")}
    empty_marker = dest / "_no_data.txt"
    known_empty = set(empty_marker.read_text().split()) if empty_marker.exists() else set()
    todo = [c for c in cand.code if c not in done and c not in known_empty]

    mb = sum(p.stat().st_size for p in dest.glob("*.parquet")) / 1e6
    logger.info(
        "candidates %d | downloaded %d | known-empty %d | remaining %d | %.0f MB",
        len(cand), len(done), len(known_empty), len(todo), mb,
    )
    if args.status:
        return
    if not todo:
        logger.info("nothing left to download")
        return

    if not os.environ.get("SOCRATA_APP_TOKEN"):
        logger.warning(
            "no SOCRATA_APP_TOKEN set -- anonymous requests are throttled hard and "
            "this will crawl. export it first."
        )

    from mgbsed.io.ideam import IdeamClient

    client = IdeamClient(timeout_s=180, max_retries=3)

    if not args.no_discover:
        logger.info("discovering which stations publish to this feed...")
        reporting = discover_reporting_stations(client, args.start, args.end)
        keep = [c for c in todo if c in reporting]
        logger.info(
            "feed carries %d stations nationwide; %d of your %d candidates are "
            "among them (%.1f%%). Skipping the rest -- use --no-discover to probe all.",
            len(reporting), len(keep), len(todo), 100 * len(keep) / max(len(todo), 1),
        )
        todo = keep
        if not todo:
            logger.warning("none of your candidates publish to this feed")
            return

    if args.max_stations:
        todo = todo[: args.max_stations]

    n_ok = n_empty = n_fail = 0
    t0 = time.time()
    for i, code in enumerate(todo, 1):
        try:
            df = fetch_station(client, code, args.start, args.end)
        except Exception as exc:  # noqa: BLE001 -- one station must not end the run
            n_fail += 1
            logger.warning("[%d/%d] %s FAILED: %s", i, len(todo), code, exc)
            continue

        if df.empty:
            # Record it, so a rerun does not pay for this station again. Many
            # catalogue stations simply do not publish to this feed.
            n_empty += 1
            with empty_marker.open("a") as fh:
                fh.write(code + "\n")
            logger.info("[%d/%d] %s no data", i, len(todo), code)
            continue

        df["datetime"] = pd.to_datetime(df.fechaobservacion)
        df["value_mm"] = pd.to_numeric(df.valorobservado, errors="coerce")
        out = df[["datetime", "value_mm"]].dropna().sort_values("datetime")
        try:
            out.to_parquet(station_path(dest, code), index=False)
        except Exception:  # noqa: BLE001 -- parquet engine missing; CSV is fine
            out.to_csv(dest / f"precip_{code}.csv", index=False)

        n_ok += 1
        rate = i / max(time.time() - t0, 1e-9)
        logger.info(
            "[%d/%d] %s  %s records  %s..%s  (%.1f st/min, ~%.0f min left)",
            i, len(todo), code, f"{len(out):,}",
            out.datetime.min().date(), out.datetime.max().date(),
            rate * 60, (len(todo) - i) / max(rate * 60, 1e-9),
        )
        time.sleep(args.pause)

    logger.info("done: %d with data, %d empty, %d failed", n_ok, n_empty, n_fail)
    logger.info("rerun to retry the failures -- finished stations are skipped")


if __name__ == "__main__":
    main()
