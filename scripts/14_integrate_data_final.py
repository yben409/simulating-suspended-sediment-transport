"""Audit data_Final, quarantine superseded products, and declare canonical sources.

Nothing is deleted. Superseded files are MOVED to ``data_Final/_superseded/``
with a note explaining why, so they stay auditable but can no longer be picked up
by a glob. Use ``--dry-run`` to see the plan without touching anything, and
``--undo`` to move everything back.

What this resolves
------------------
data_Final holds two generations of several products, from before and after the
domain correction described in its own docs. The README frames the climate split
as basin-vs-strip; it is actually basin-vs-strip-vs-obsolete. Concretely, these
cover only -75.4..-73.7, 8.2..11.3 -- the pre-correction box, roughly the lower
basin -- while the corrected domain is -77.0..-72.3, 1.4..11.4:

    01_climate/era5land_basin/era5land_<year>_M<month>.nc   (78 files)
    02_dem/processed_cop30/cop30_dem.tif
    02_dem/processed_cop30/dem_coarse.tif
    03_landcover/processed/landcover_hydro_30m.tif

Loading them would silently model the lower basin only, with no error anywhere:
every file opens, every CRS matches, the numbers are simply for the wrong place.
That is exactly the failure mode worth a hard barrier rather than a comment.

Kept, and declared canonical, in ``config/data_sources.yaml``: the 294-station
precipitation series, the IGAC soil survey and its per-minibacia parameters,
ERA5-Land basin+strip, the corrected COP90 DEM, and the 8,672-minibacia basin
structure (257,097 km2 -- 99.9%% of the published Magdalena area).
"""
from __future__ import annotations

import argparse
import logging
import re
import shutil
from pathlib import Path

import yaml

logger = logging.getLogger("integrate")

ROOT = Path("data_Final")
QUARANTINE = ROOT / "_superseded"

# The pre-correction domain, for reference in the quarantine note.
OLD_BOX = "(-75.4, 8.2, -73.7, 11.3)"
NEW_BOX = "(-77.0, 1.4, -72.3, 11.4)"

REASON = (
    f"covers only {OLD_BOX} -- the pre-correction domain, roughly the lower basin. "
    f"The corrected domain is {NEW_BOX}."
)


def superseded_files() -> list[tuple[Path, str]]:
    """(path, reason) for every file that must not be used."""
    out: list[tuple[Path, str]] = []

    # ERA5-Land on the old box: era5land_<year>_M<mm>.nc, as opposed to the
    # corrected era5land_basin_<year>_M<mm>.nc which must be kept.
    old_era5 = re.compile(r"^era5land_(19|20)\d\d_M\d\d\.nc$")
    for f in sorted((ROOT / "01_climate" / "era5land_basin").glob("*.nc")):
        if old_era5.match(f.name):
            out.append((f, f"ERA5-Land on the old domain: {REASON}"))

    for rel in ("02_dem/processed_cop30/cop30_dem.tif",
                "02_dem/processed_cop30/dem_coarse.tif",
                "03_landcover/processed/landcover_hydro_30m.tif"):
        f = ROOT / rel
        if f.exists():
            out.append((f, f"{REASON} Use the corrected COP90 DEM / WorldCover tiles instead."))

    # A stray SQLite journal: if it is ever replayed it can corrupt the gpkg.
    j = ROOT / "04_soils/processed/soils_magdalena_merged_4326.gpkg-journal"
    if j.exists():
        out.append((j, "stray SQLite journal from an interrupted write; not data"))

    return out


CANONICAL = {
    "note": (
        "Canonical data sources after the data_Final audit. Paths are relative to "
        "the project root. Anything under data_Final/_superseded/ is deliberately "
        "excluded -- see the README there."
    ),
    "basin_domain": {"lon_min": -77.0, "lat_min": 1.4, "lon_max": -72.3, "lat_max": 11.4},
    "dem": {
        "source": "Copernicus COP90 via OpenTopography, corrected domain",
        "archive": "data_Final/02_dem/raw_cop90_opentopography/rasters_COP90_Correcte_Corrdinatzs.tar.gz",
        "member": "output_hh.tif",
        "resolution_deg": 0.000833,
        "note": "the processed_cop30 GeoTIFFs are on the OLD domain and are quarantined",
    },
    "soils": {
        "primary": "IGAC national field survey",
        "minibacia_params": "data_Final/04_soils/processed/minibacia_soil_params.csv",
        "rasters": "data_Final/04_soils/processed/soil_{family,depth,drainage}_igac.tif",
        "merged_polygons": "data_Final/04_soils/processed/soils_magdalena_merged_4326.gpkg",
        "gap_fill": "data_Final/04_soils/raw_soilgrids_global/",
        "note": (
            "IGAC is primary; SoilGrids classes 95% of the basin as Fine against "
            "IGAC's 38%, so SoilGrids is comparison and gap-fill only"
        ),
    },
    "landcover": {
        "source": "ESA WorldCover 2021 v200",
        "tiles": "data/raw/landcover/",
        "note": (
            "18 tiles over (-78,1,-71,12), already downloaded. The 30 m "
            "landcover_hydro product in data_Final is on the OLD domain -- quarantined. "
            "Land cover is 2021 but the study runs 2009-2018: the C factor is applied "
            "as static across a decade of changing land use. Prefer IDEAM/IGAC CORINE "
            "(2010-2012 and 2018 epochs) if obtainable."
        ),
    },
    "climate": {
        "source": "ERA5-Land (9 km), 7 variables: tp t2m d2m ssrd u10 v10 sp",
        "basin": "data_Final/01_climate/era5land_basin/era5land_basin_*.nc",
        "east_strip": "data_Final/01_climate/era5land_east_strip/era5land_strip_*.nc",
        "years_available": "2009-2017",
        "MISSING": "2008 and 2018 -- both domains, all months",
        "note": (
            "basin covers to -72.9, strip -72.8 to -72.3; adjacent, not overlapping, "
            "so they mosaic cleanly at 0.1 deg. The mosaic has not been run yet."
        ),
    },
    "precipitation": {
        "source": "IDEAM conventional gauges via DHIME",
        "daily": "data_Final/05_precipitation/processed/precip_gauges_daily.csv",
        "inventory": "data_Final/05_precipitation/processed/precip_gauges_inventory.csv",
        "stations": 294,
        "station_days": 686752,
        "period": "2008-2018",
        "note": "missing values are BLANK, not zero; 20% of records are Preliminar",
    },
    "discharge": {
        "source": "IDEAM DHIME",
        "raw": "data/raw/ideam/discharge/",
        "stations": "data_Final/06_discharge/processed/stations_discharge_coords.csv",
        "gauge_minibacia": "data_Final/06_discharge/processed/gauge_minibacia.csv",
        "rating_curves": "data_Final/06_discharge/processed/rating_curves.csv",
        "note": "data_Final's raw discharge is byte-identical to data/raw/ideam/discharge/",
    },
    "sediment": {
        "source": "IDEAM DHIME, variable CM (mean daily concentration)",
        "raw": "data/raw/ideam/dhime/",
        "stations": "data_Final/07_sediment/processed/stations_sediment.csv",
        "note": (
            "data_Final's sediment is 100% duplicate of data/raw/ideam/dhime/ -- "
            "8 files byte-identical, 8 identical content under different names. "
            "data/ is canonical because its filenames carry the year range."
        ),
    },
    "basin_structure": {
        "minibacias": "data_Final/08_basin_structure/processed/minibacias.csv",
        "raster": "data_Final/08_basin_structure/processed/minibacias.tif",
        "urh_fractions": "data_Final/08_basin_structure/processed/urh_fractions.csv",
        "n_minibacias": 8672,
        "area_km2": 257097,
        "n_urh": 24,
        "note": (
            "257,097 km2 is 99.9% of the published 257,438 km2 -- better than the "
            "234,407 km2 (91%) from build_basin on COP90 at 270 m. BUT this table "
            "carries only id/area_km2/downstream: no reach length, slope, bed "
            "elevation, width, depth or floodplain curves, all of which the "
            "local-inertial router requires. Those must still be derived from the DEM."
        ),
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report the plan, change nothing")
    ap.add_argument("--undo", action="store_true", help="move quarantined files back")
    ap.add_argument("--config-out", default="config/data_sources.yaml")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    if not ROOT.exists():
        raise SystemExit(f"{ROOT} not found")

    if args.undo:
        n = 0
        for f in sorted(QUARANTINE.rglob("*")):
            if f.is_file() and f.name != "README.md":
                dest = ROOT / f.relative_to(QUARANTINE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(dest))
                n += 1
        logger.info("restored %d files from quarantine", n)
        return

    items = superseded_files()
    total_mb = sum(f.stat().st_size for f, _ in items) / 1e6
    logger.info("%d files to quarantine, %.0f MB", len(items), total_mb)
    for f, why in items:
        logger.info("  %-64s %s", str(f.relative_to(ROOT)), why[:70])

    if args.dry_run:
        logger.info("dry run -- nothing moved")
    else:
        QUARANTINE.mkdir(parents=True, exist_ok=True)
        for f, _ in items:
            dest = QUARANTINE / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dest))

        lines = [
            "# Superseded — do not use",
            "",
            "Moved here by `scripts/14_integrate_data_final.py`. **Nothing was deleted.**",
            "Restore with `python scripts/14_integrate_data_final.py --undo`.",
            "",
            f"All of these cover only `{OLD_BOX}` — the pre-correction domain, roughly",
            f"the lower basin — while the corrected domain is `{NEW_BOX}`.",
            "",
            "They are quarantined rather than commented because the failure is silent:",
            "every file opens cleanly, the CRS matches, and the model would simply run",
            "on the wrong part of the basin with no error anywhere.",
            "",
            "| File | Reason |",
            "|---|---|",
        ]
        lines += [f"| `{f.relative_to(ROOT)}` | {why} |" for f, why in items]
        (QUARANTINE / "README.md").write_text("\n".join(lines) + "\n")
        logger.info("moved %d files to %s", len(items), QUARANTINE)

    out = Path(args.config_out)
    if not args.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(CANONICAL, sort_keys=False, allow_unicode=True))
        logger.info("wrote %s", out)

    print()
    print("REMAINING GAPS")
    print("  1. ERA5-Land 2008 and 2018 missing (both domains) -- 2018 is a study year")
    print("     and the best-observed sediment year (42 stations).")
    print("  2. ERA5-Land basin+strip mosaic not yet built.")
    print("  3. minibacias.csv has no reach geometry; the router needs it derived")
    print("     from the corrected COP90 DEM.")
    print("  4. Land cover is 2021 applied to 2009-2018 as static.")


if __name__ == "__main__":
    main()
