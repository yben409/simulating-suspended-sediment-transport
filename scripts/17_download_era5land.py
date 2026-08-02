"""Download the ERA5-Land months missing from data_Final (2008 and 2018).

Matches the collaborators' existing files exactly -- same dataset, same two
domains, same variables, same monthly split, same filenames -- so new files drop
straight into the folders the forcing script already reads.

    reanalysis-era5-land, 0.1 deg
    basin  [N 11.40, W -77.00, S  1.40, E -72.90]  -> era5land_basin_<Y>_M<MM>.nc
    strip  [N 11.40, W -72.80, S  1.40, E -72.30]  -> era5land_strip_<Y>_M<MM>.nc

The two domains are ADJACENT, not overlapping: basin ends at -72.90, strip starts
at -72.80, exactly one 0.1 deg cell apart. Requesting them as one box instead
would be simpler but would not reproduce the existing grid, and mixing grids
across years is the kind of difference that survives every shape check and then
shifts the interpolation.

This is a DIFFERENT CDS dataset from scripts/08_download_era5.py, which requests
``reanalysis-era5-single-levels`` at 0.25 deg. ERA5-Land is the better forcing
here: 9 km instead of 31 km, and land-only, so coastal cells are not diluted by
sea-surface values.

One request per (domain, variable-set, month) -- 12 months x 2 domains = 24 per
year. Existing files are skipped, so rerun freely.

Usage
-----
    python scripts/17_download_era5land.py --status
    python scripts/17_download_era5land.py --years 2018
    python scripts/17_download_era5land.py --years 2008 2018
"""
from __future__ import annotations

import argparse
import calendar
import logging
import sys
from pathlib import Path

logger = logging.getLogger("era5land")

DATASET = "reanalysis-era5-land"

# Short name in the files -> CDS variable name.
VARIABLES = {
    "tp": "total_precipitation",
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "ssrd": "surface_solar_radiation_downwards",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "sp": "surface_pressure",
}

# CDS area order is [North, West, South, East].
DOMAINS = {
    "basin": {"area": [11.40, -77.00, 1.40, -72.90],
              "dir": "data_Final/01_climate/era5land_basin",
              "prefix": "era5land_basin"},
    "strip": {"area": [11.40, -72.80, 1.40, -72.30],
              "dir": "data_Final/01_climate/era5land_east_strip",
              "prefix": "era5land_strip"},
}


def missing(years: list[int]) -> list[tuple[str, int, int]]:
    out = []
    for dom, cfg in DOMAINS.items():
        d = Path(cfg["dir"])
        for y in years:
            for m in range(1, 13):
                if not (d / f"{cfg['prefix']}_{y}_M{m:02d}.nc").exists():
                    out.append((dom, y, m))
    return out


def report(years: list[int]) -> list[tuple[str, int, int]]:
    miss = missing(years)
    print()
    for dom, cfg in DOMAINS.items():
        d = Path(cfg["dir"])
        for y in years:
            have = [m for m in range(1, 13)
                    if (d / f"{cfg['prefix']}_{y}_M{m:02d}.nc").exists()]
            marks = "".join("#" if m in have else "." for m in range(1, 13))
            print(f"  {dom:6} {y}  [{marks}]  {len(have)}/12")
    print(f"\n  {len(miss)} file(s) to download\n")
    return miss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2008, 2018])
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    miss = report(args.years)
    if args.status or not miss:
        if not miss and not args.status:
            logger.info("nothing to download")
        return

    if not (Path.home() / ".cdsapirc").exists():
        sys.exit("no ~/.cdsapirc -- see scripts/08_download_era5.py for the format")

    import cdsapi

    client = cdsapi.Client()
    logger.info("%d requests; ERA5-Land queues are slower than ERA5, budget hours",
                len(miss))

    ok = fail = 0
    for dom, y, m in miss:
        cfg = DOMAINS[dom]
        dest = Path(cfg["dir"]) / f"{cfg['prefix']}_{y}_M{m:02d}.nc"
        dest.parent.mkdir(parents=True, exist_ok=True)
        ndays = calendar.monthrange(y, m)[1]

        logger.info("requesting %s %d-%02d (%d days)", dom, y, m, ndays)
        try:
            client.retrieve(
                DATASET,
                {
                    "variable": list(VARIABLES.values()),
                    "year": str(y),
                    "month": f"{m:02d}",
                    "day": [f"{d:02d}" for d in range(1, ndays + 1)],
                    "time": [f"{h:02d}:00" for h in range(24)],
                    "area": cfg["area"],
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                },
                str(dest),
            )
            ok += 1
            logger.info("  -> %s (%.0f MB)", dest.name, dest.stat().st_size / 1e6)
        except Exception as exc:  # noqa: BLE001 -- one month must not end the run
            fail += 1
            logger.error("  %s %d-%02d FAILED: %s", dom, y, m, exc)

    logger.info("done: %d downloaded, %d failed", ok, fail)
    report(args.years)
    if ok:
        logger.info(
            "verify the new files match the existing grid before using them:\n"
            "  basin should be 42 lon x 101 lat, strip 6 x 101"
        )


if __name__ == "__main__":
    main()
