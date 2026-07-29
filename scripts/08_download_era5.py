"""Download ERA5 reanalysis for the Magdalena basin -- the ETp forcing.

Six variables x three years = 18 requests, one file per (variable, year) so a
failure costs one file rather than the set. Files already present are skipped, so
this is safe to rerun as often as you like.

Why these six: Penman-Monteith needs every term of the energy and aerodynamic
balance, and ERA5 is the only source that supplies all of them consistently.

    2m_temperature                     saturation vapour pressure, slope Delta
    2m_dewpoint_temperature            actual vapour pressure -> vapour deficit
    surface_pressure                   psychrometric constant gamma
    10m_u_component_of_wind            wind speed (with v10) -> aerodynamic term
    10m_v_component_of_wind            wind is a vector; speed = sqrt(u^2+v^2)
    surface_solar_radiation_downwards  net radiation -> energy term

The alternative, Hargreaves-Samani, needs only Tmin/Tmax but ignores humidity and
wind, which is a poor trade in a humid tropical basin. ERA5 removes that
approximation entirely.

Requires a Copernicus CDS account and ``~/.cdsapirc``:

    url: https://cds.climate.copernicus.eu/api
    key: <your-key>

Register at https://cds.climate.copernicus.eu/ and accept the ERA5 licence on the
dataset page, or every request fails with a licence error.

Queue times of hours per request are normal -- the CDS is a shared queue and
accumulated fields such as ssrd are the slowest. A request sitting at 0% CPU is
waiting, not hung.

Usage
-----
    python scripts/08_download_era5.py --status     # report, download nothing
    python scripts/08_download_era5.py              # download what is missing
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger("era5")

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_solar_radiation_downwards",
]

# Driven by config/magdalena.yaml period (warmup_start..end). Kept as a
# literal default so the script still runs standalone.
YEARS = [2015, 2016, 2017, 2018, 2019]

# CDS order is [North, West, South, East]. This is NOT the
# (lon_min, lat_min, lon_max, lat_max) convention used elsewhere in this project;
# swapping them returns a valid file for the wrong part of the world.
AREA_NWSE = [12.0, -78.0, 1.0, -71.0]


def years_from_config(config_path: str) -> list[int]:
    """Every calendar year the simulation touches, warm-up included."""
    import yaml

    period = yaml.safe_load(Path(config_path).read_text())["period"]
    import pandas as pd

    first = pd.Timestamp(period["warmup_start"]).year
    last = pd.Timestamp(period["end"]).year
    return list(range(first, last + 1))


def report(dest_dir: Path, variables: list[str], years: list[int]) -> list[tuple[str, int]]:
    """Print what is present and return the missing (variable, year) pairs."""
    missing: list[tuple[str, int]] = []
    total_mb = 0.0

    print(f"\nERA5 status in {dest_dir}\n")
    print(f"  {'variable':38} " + "  ".join(f"{y}" for y in years))
    print("  " + "-" * (38 + 6 * len(years)))
    for var in variables:
        marks = []
        multi = sorted(dest_dir.glob(f"era5_{var}_[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9].nc"))
        for year in years:
            path = dest_dir / f"era5_{var}_{year}.nc"
            # A multi-year file covers this year too -- see download_era5_multiyear.
            covered = any(
                int(m.stem.split("_")[-2]) <= year <= int(m.stem.split("_")[-1])
                for m in multi
            )
            if path.exists() or covered:
                marks.append("  ok  ")
                if path.exists():
                    total_mb += path.stat().st_size / 1e6
            else:
                marks.append("  --  ")
                missing.append((var, year))
        print(f"  {var:38} " + "".join(marks))

    have = len(variables) * len(years) - len(missing)
    print(f"\n  {have}/{len(variables) * len(years)} files, {total_mb:.0f} MB on disk")
    if missing:
        print(f"  {len(missing)} missing:")
        for var, year in missing:
            print(f"    - {var} {year}")
    else:
        print("  complete -- 05_build_forcing.py will now auto-select era5")
    print()
    return missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest-dir", default="data/raw/era5")
    ap.add_argument("--status", action="store_true",
                    help="report what is present and exit without downloading")
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="default: every year in the config period")
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--variables", nargs="+", default=VARIABLES)
    ap.add_argument("--multiyear", action="store_true",
                    help="one request per VARIABLE covering all years, instead of "
                         "one per (variable, year). The CDS cost is queue time, not "
                         "transfer, so this is ~8x faster for a multi-year study "
                         "period. A failure loses all years for that variable.")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.years is None:
        args.years = years_from_config(args.config)
        logger.info("years from %s: %s", args.config,
                    ", ".join(str(y) for y in args.years))

    dest = Path(args.dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    missing = report(dest, args.variables, args.years)

    if args.status:
        return
    if not missing:
        logger.info("nothing to download")
        return

    if not (Path.home() / ".cdsapirc").exists():
        sys.exit(
            "no ~/.cdsapirc found. Register at https://cds.climate.copernicus.eu/ "
            "then write:\n"
            "  url: https://cds.climate.copernicus.eu/api\n"
            "  key: <your-key>"
        )

    if args.multiyear:
        from mgbsed.io.datasets import download_era5_multiyear

        needed_vars = sorted({var for var, _ in missing})
        logger.info(
            "multiyear mode: %d request(s) for %d-%d instead of %d per-year "
            "requests. Each waits in the queue once.",
            len(needed_vars), min(args.years), max(args.years), len(missing),
        )
        for var in needed_vars:
            try:
                download_era5_multiyear([var], args.years, area=AREA_NWSE, dest_dir=dest)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "%s %d-%d failed: %s -- retry this variable per-year without "
                    "--multiyear if the request was rejected for size",
                    var, min(args.years), max(args.years), exc,
                )
        report(dest, args.variables, args.years)
        return

    from mgbsed.io.datasets import download_era5

    logger.info(
        "downloading %d files; queue waits of 2-4 h per request are normal, so "
        "budget accordingly -- consider --multiyear. Present files are skipped.",
        len(missing),
    )
    # One variable at a time so the log stays readable and a failure is
    # attributable. download_era5 skips files that already exist.
    for var, year in missing:
        try:
            download_era5([var], [year], area=AREA_NWSE, dest_dir=dest)
        except Exception as exc:  # noqa: BLE001 -- one failure must not end the run
            logger.error("%s %d failed: %s", var, year, exc)

    report(dest, args.variables, args.years)


if __name__ == "__main__":
    main()
