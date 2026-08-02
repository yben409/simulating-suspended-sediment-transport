"""Merge the per-station precipitation downloads into per-department files.

The downloader writes one file per station because that is what makes it
resumable -- a crash costs the station in flight, not the run. This script turns
that into the per-department layout the rest of the raw data uses
(``caudal_<dept>.csv``, ``ssc_<dept>_<years>.csv``), so precipitation is stored
the same way as discharge and sediment.

Two outputs per department, because the sub-daily records are the reason for
using IDEAM at all but are far too bulky to work with directly:

  precip_<dept>_<first>_<last>.csv          daily totals -- the model forcing
  subdaily/precip_<dept>_subdaily.parquet   raw ~10-min records -- for alpha_tc

Daily totals are computed only from days that actually reported, and the number
of sub-daily observations behind each total is kept. A day with 4 observations
and a day with 144 both produce a "daily total", but the first is missing most of
its rain; without the count that distinction is invisible downstream.

Usage
-----
    python scripts/13_consolidate_precip.py
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("consolidate")

# Below this, a "daily total" is really a partial sum. IDEAM gauges reporting
# properly give ~144 records/day (10-min); many older ones give 1-4 synoptic
# readings. Both are useful, but not interchangeable.
MIN_OBS_FOR_RELIABLE_DAILY = 12


def load_station(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, parse_dates=["datetime"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="data/raw/ideam/precip")
    ap.add_argument("--out-dir", default="data/raw/ideam/precip_by_department")
    ap.add_argument("--candidates",
                    default="data/raw/ideam/precip_gauge_candidates_subset.csv")
    ap.add_argument("--keep-subdaily", action="store_true", default=True)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    src = Path(args.src_dir)
    files = sorted(src.glob("precip_*.parquet")) + sorted(src.glob("precip_*.csv"))
    if not files:
        raise SystemExit(f"no station files in {src} -- run 12_download_ideam_precip.py first")

    cand = pd.read_csv(args.candidates, dtype={"code": str})
    meta = cand.set_index("code")
    logger.info("%d station files, %d catalogue entries", len(files), len(meta))

    out = Path(args.out_dir)
    (out / "subdaily").mkdir(parents=True, exist_ok=True)

    by_dept: dict[str, list[pd.DataFrame]] = {}
    raw_by_dept: dict[str, list[pd.DataFrame]] = {}
    orphans = 0

    for f in files:
        code = f.stem.replace("precip_", "")
        if code not in meta.index:
            orphans += 1
            continue
        dept = str(meta.loc[code, "departamento"])

        raw = load_station(f)
        if raw.empty:
            continue
        raw["station"] = code
        raw["datetime"] = pd.to_datetime(raw["datetime"])

        day = raw.groupby(raw.datetime.dt.floor("D")).value_mm.agg(
            precip_mm="sum", n_obs="size"
        ).reset_index().rename(columns={"datetime": "date"})
        day["station"] = code
        day["name"] = meta.loc[code, "nombre"]
        day["reliable"] = day.n_obs >= MIN_OBS_FOR_RELIABLE_DAILY

        by_dept.setdefault(dept, []).append(day)
        if args.keep_subdaily:
            raw_by_dept.setdefault(dept, []).append(raw[["station", "datetime", "value_mm"]])

    if orphans:
        logger.warning("%d station files had no catalogue entry and were skipped", orphans)

    rows = []
    for dept, frames in sorted(by_dept.items()):
        daily = pd.concat(frames, ignore_index=True).sort_values(["station", "date"])
        slug = dept.lower().replace(" ", "").replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o")
        y0, y1 = daily.date.dt.year.min(), daily.date.dt.year.max()
        dest = out / f"precip_{slug}_{y0}_{y1}.csv"
        daily[["station", "name", "date", "precip_mm", "n_obs", "reliable"]].to_csv(dest, index=False)

        if args.keep_subdaily and dept in raw_by_dept:
            sub = pd.concat(raw_by_dept[dept], ignore_index=True)
            sub_dest = out / "subdaily" / f"precip_{slug}_subdaily.parquet"
            try:
                sub.to_parquet(sub_dest, index=False)
            except Exception:  # noqa: BLE001 -- parquet engine missing
                sub.to_csv(sub_dest.with_suffix(".csv"), index=False)

        pct = 100 * daily.reliable.mean()
        rows.append(dict(department=dept, stations=daily.station.nunique(),
                         station_days=len(daily), first=y0, last=y1,
                         pct_reliable=pct,
                         mean_mm_day=daily.loc[daily.reliable, "precip_mm"].mean()))
        logger.info("%-22s %4d stations  %8s station-days  %.0f%% reliable  -> %s",
                    dept, daily.station.nunique(), f"{len(daily):,}", pct, dest.name)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "_summary.csv", index=False)
    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print()
    logger.info(
        "'reliable' means >= %d sub-daily observations that day. Days below that "
        "are partial sums, not true daily totals -- filter on it before using the "
        "data as forcing.", MIN_OBS_FOR_RELIABLE_DAILY,
    )


if __name__ == "__main__":
    main()
