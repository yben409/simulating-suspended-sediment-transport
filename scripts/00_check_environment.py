#!/usr/bin/env python
"""Check that the environment can actually run the pipeline, before you start.

Reports, in order of how likely it is to stop you:

  1. free disk space against the estimated data footprint,
  2. which Python packages are present,
  3. whether the data-source credentials are configured,
  4. whether the config files parse.

Usage
-----
    python scripts/00_check_environment.py
    python scripts/00_check_environment.py --config config/magdalena.yaml
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"
OK, FAIL, WARN = f"{GREEN}ok{RESET}  ", f"{RED}FAIL{RESET}", f"{YELLOW}warn{RESET}"

CORE = ["numpy", "pandas", "scipy", "yaml"]
IO = ["xarray", "netCDF4", "requests"]
GEO = ["rasterio", "rioxarray", "geopandas", "shapely", "pyproj", "pysheds"]
ML = ["sklearn", "joblib"]
OPTIONAL = ["lightgbm", "optuna", "shap", "matplotlib", "tqdm",
            "cdsapi", "pystac_client", "planetary_computer", "numba"]

STAGE_NEEDS = {
    "physics core + calibration": CORE,
    "reading/writing model output": IO,
    "DEM + basin preprocessing": GEO,
    "machine learning": ML,
    "remote sensing": ["pystac_client", "planetary_computer"],
    "ERA5 download": ["cdsapi"],
}


def check_packages() -> dict[str, bool]:
    print("\n== Python packages ==")
    print(f"  interpreter: {sys.executable}")
    print(f"  version:     {sys.version.split()[0]}\n")

    present: dict[str, bool] = {}
    for label, group in (("core", CORE), ("io", IO), ("geospatial", GEO),
                         ("ml", ML), ("optional", OPTIONAL)):
        print(f"  [{label}]")
        for mod in group:
            try:
                m = importlib.import_module(mod)
                v = getattr(m, "__version__", "?")
                print(f"    {OK} {mod:<22} {v}")
                present[mod] = True
            except ImportError:
                marker = WARN if label == "optional" else FAIL
                print(f"    {marker} {mod:<22} not installed")
                present[mod] = False
        print()
    return present


def check_stages(present: dict[str, bool]) -> None:
    print("== What you can run right now ==\n")
    for stage, needs in STAGE_NEEDS.items():
        missing = [m for m in needs if not present.get(m, False)]
        if missing:
            print(f"  {FAIL} {stage}")
            print(f"        missing: {', '.join(missing)}")
        else:
            print(f"  {OK} {stage}")
    print()


def check_disk(bbox, n_years: int) -> None:
    print("== Disk ==\n")
    try:
        from mgbsed.io.datasets import estimate_disk_requirements

        est = estimate_disk_requirements(bbox=bbox, n_years=n_years)
        for line in str(est).splitlines():
            print(f"  {line}")
        needed = est.total_gb * 1.5
    except Exception as exc:  # noqa: BLE001
        print(f"  {WARN} could not estimate footprint: {exc}")
        needed = 60.0

    print()
    for label, path in (("repo", REPO), ("home", Path.home())):
        usage = shutil.disk_usage(path)
        free_gb = usage.free / 1e9
        marker = OK if free_gb >= needed else FAIL
        print(f"  {marker} {label:<6} {free_gb:8.1f} GB free of {usage.total / 1e9:.0f} GB")

    print(f"\n  Need roughly {needed:.0f} GB (raw data x 1.5 for intermediates).")
    if shutil.disk_usage(REPO).free / 1e9 < needed:
        print(f"""
  {RED}This is a blocker.{RESET} Options, cheapest first:
    1. Point the data paths at an external drive: edit data.*.path in the config.
    2. Shrink the domain -- run one sub-basin (e.g. Cauca only) first.
    3. Use HydroSHEDS 15-arcsec instead of a 3-arcsec DEM (~25x smaller).
    4. Skip the optical-imagery validation, the largest single item.
  The physics core, calibration and ML layers need almost no disk; it is the
  raw DEM, ERA5 and imagery that dominate.""")
    print()


def check_credentials() -> None:
    print("== Credentials ==\n")

    token = os.environ.get("SOCRATA_APP_TOKEN")
    if token:
        print(f"  {OK} SOCRATA_APP_TOKEN set ({len(token)} chars)")
    else:
        print(f"  {WARN} SOCRATA_APP_TOKEN not set -- IDEAM downloads will be throttled")
        print("        free token: https://evergreen.data.socrata.com/signup")

    cdsrc = Path.home() / ".cdsapirc"
    if cdsrc.exists():
        print(f"  {OK} ~/.cdsapirc present (ERA5)")
    else:
        print(f"  {WARN} ~/.cdsapirc missing -- ERA5 download unavailable")
        print("        register: https://cds.climate.copernicus.eu/")

    print(f"""
  {YELLOW}Not obtainable by any script:{RESET}
    - IDEAM suspended sediment concentration
    - IDEAM discharge (only river LEVEL is published openly)
    - IDEAM stage-discharge rating curves
  All three need a formal request at https://atencionciudadano.ideam.gov.co/
  Generate the request text with:
      python scripts/01_survey_ideam.py --write-request
  Submit it early -- turnaround is weeks, and the sediment calibration is
  blocked until it arrives.
""")


def check_config(config_path: Path) -> tuple[tuple[float, float, float, float], int]:
    print("== Configuration ==\n")
    bbox = (-78.0, 1.0, -71.0, 12.0)
    n_years = 3
    try:
        from mgbsed.config import load_config

        cfg = load_config(config_path)
        print(f"  {OK} {config_path.name} parsed")
        print(f"        project:     {cfg.name}")
        print(f"        period:      {cfg.period.start.date()} .. {cfg.period.end.date()}"
              f" ({cfg.period.n_days} days, {cfg.period.n_warmup_days} warm-up)")
        print(f"        stations:    {len(cfg.stations)}"
              f" ({len(cfg.calibration_stations())} calibration,"
              f" {len(cfg.ssc_stations())} with SSC)")
        print(f"        events:      {len(cfg.events)}")
        for ev in cfg.events:
            print(f"          - {ev.key:<24} {ev.start.date()}..{ev.end.date()}  ({ev.kind})")
        print(f"        HRUs:        {len(cfg.hru_params.get('hrus', []))}")

        area = cfg.get("data.climate.area")
        if area and len(area) == 4:
            north, west, south, east = area
            bbox = (west, south, east, north)
        n_years = max(cfg.period.end.year - cfg.period.warmup_start.year + 1, 1)

        n_verify = sum(
            1 for s in cfg.stations
            if s.code.startswith(("21", "23", "24", "25", "26", "29"))
        )
        if n_verify:
            print(f"\n  {WARN} {n_verify} station code(s) in the config are unverified "
                  "placeholders.")
            print("        Resolve them against the real catalogue:")
            print("          python scripts/01_survey_ideam.py --catalog")
    except Exception as exc:  # noqa: BLE001
        print(f"  {FAIL} could not load {config_path}: {exc}")
    print()
    return bbox, n_years


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/magdalena.yaml")
    args = ap.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO / config_path

    print("=" * 72)
    print("MGB-SED environment check")
    print("=" * 72)

    bbox, n_years = check_config(config_path)
    present = check_packages()
    check_stages(present)
    check_disk(bbox, n_years)
    check_credentials()

    blockers = [m for m in CORE + IO if not present.get(m, False)]
    if blockers:
        print(f"{RED}Core packages missing: {', '.join(blockers)}{RESET}")
        print("Create the full environment with:\n  mamba env create -f environment.yml\n")
        return 1

    print(f"{GREEN}Core is ready.{RESET} Next: python scripts/99_demo_synthetic.py\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
