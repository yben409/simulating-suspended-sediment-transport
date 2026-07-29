"""Download CHIRPS v2 daily rainfall for every year in the config period.

CHIRPS is the precipitation forcing. It is a fallback for the IDEAM rain gauges,
chosen for a concrete reason rather than convenience: the datos.gov.co API timed
out after 450 of 2,689 candidate gauges, and a probe found only ~15% of
catalogue-"operating" gauges publish to the feed at all. CHIRPS is
satellite-plus-gauge at 0.05 degrees, complete from 1981, and covers the upper
Cauca and the eastern flank where the IDEAM network is thin.

Files are global, ~1.1 GB per year, and already-present years are skipped.

Usage
-----
    python scripts/09_download_chirps.py --status
    python scripts/09_download_chirps.py
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

logger = logging.getLogger("chirps")

GB_PER_YEAR = 1.15


def years_from_config(config_path: str) -> list[int]:
    import pandas as pd
    import yaml

    period = yaml.safe_load(Path(config_path).read_text())["period"]
    first = pd.Timestamp(period["warmup_start"]).year
    last = pd.Timestamp(period["end"]).year
    return list(range(first, last + 1))


def report(dest_dir: Path, years: list[int]) -> list[int]:
    missing, total_gb = [], 0.0
    print(f"\nCHIRPS status in {dest_dir}\n")
    for year in years:
        path = dest_dir / f"chirps-v2.0.{year}.days_p05.nc"
        if path.exists():
            gb = path.stat().st_size / 1e9
            total_gb += gb
            print(f"  {year}   ok    {gb:.2f} GB")
        else:
            print(f"  {year}   --")
            missing.append(year)
    print(f"\n  {len(years) - len(missing)}/{len(years)} years, {total_gb:.1f} GB on disk")
    if missing:
        need = len(missing) * GB_PER_YEAR
        free = shutil.disk_usage(dest_dir).free / 1e9
        print(f"  {len(missing)} missing: {', '.join(str(y) for y in missing)}")
        print(f"  need ~{need:.1f} GB, {free:.0f} GB free")
        if free < need * 1.2:
            print("  WARNING: not much headroom -- free space before downloading")
    print()
    return missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest-dir", default="data/raw/chirps")
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--years", type=int, nargs="+", default=None)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    years = args.years or years_from_config(args.config)
    dest = Path(args.dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    missing = report(dest, years)

    if args.status or not missing:
        if not missing and not args.status:
            logger.info("nothing to download")
        return

    from mgbsed.io.datasets import download_chirps

    logger.info("downloading %d year(s): %s", len(missing),
                ", ".join(str(y) for y in missing))
    download_chirps(missing, dest_dir=dest)
    report(dest, years)


if __name__ == "__main__":
    main()
