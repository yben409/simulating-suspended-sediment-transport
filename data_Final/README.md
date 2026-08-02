# data_Final — complete data holdings, Magdalena–Cauca MGB-SED

Every dataset collected for the **suspended-sediment / ENSO study of the Magdalena–Cauca basin**,
reorganized by **dataset type**, and within each type split by **data source**.

This folder is a **complete, verified copy** of `data/` — same bytes, different organization.
Nothing was filtered, sampled or dropped.

- **666 files · 7.49 GB · 8 dataset types**
- Verified file-by-file (existence + byte size) against `data/`; see `MANIFEST.csv`
- Regenerate with: `python src/build_data_final.py all`

---

## Why files are split the way they are

Most datasets exist in **two independent versions**, and mixing them would destroy the ability to
audit which one a result came from. The split is always **raw source** vs **processed product**,
and where two *providers* exist, by provider:

| Dataset | Source A | Source B | Why both are kept |
|---|---|---|---|
| Climate | ERA5-Land **basin** domain | ERA5-Land **east strip** | The strip extends the domain eastward after the domain correction (`docs/15_domain_correction.md`); they must be mosaicked, not merged blindly |
| Soils | **IGAC** national field survey | **SoilGrids** global ML model | They disagree fundamentally — SoilGrids calls 95 % of the basin "Fine", IGAC 38 %. IGAC is primary; SoilGrids is gap-fill + comparison |
| Precipitation | IDEAM **conventional** (manual gauges, DHIME) | IDEAM **automatic** network | Conventional is the calibration dataset; automatic was assessed for viability (notebook 10) |
| Precipitation downloads | collaborator **TWILL** | collaborator **OMAR** | Two people downloaded different departments; provenance must stay traceable |
| Discharge | collaborator **TWILL** | collaborator **OMAR** | Same reason |
| DEM | Copernicus **COP90** tarballs | processed **COP30** GeoTIFF | Different resolutions, different stages |
| Land cover | ESA WorldCover **raw archive** | processed 30 m tiles | — |

---

## Structure

```
data_Final/
├── README.md                      <- this file
├── MANIFEST.csv                   <- every file: original path -> new path, bytes
├── 00_docs/                       <- the original data/README.md, archived
│
├── 01_climate/                                            294 files · 5145 MB
│   ├── era5land_basin/            186 nc   4517 MB   main basin domain, monthly files
│   └── era5land_east_strip/       108 nc    628 MB   eastward domain extension
│
├── 02_dem/                                                  5 files ·  710 MB
│   ├── raw_cop90_opentopography/    3 files 463 MB   COP90 tarballs (+ .properties)
│   └── processed_cop30/             2 tif  247 MB    cop30_dem.tif, dem_coarse.tif
│
├── 03_landcover/                                            4 files ·  855 MB
│   ├── raw_esa_worldcover/          1 zip  684 MB    Terrascope download archive
│   └── processed/                   3 files 171 MB   landcover_hydro_30m.tif + 2 WorldCover tiles
│
├── 04_soils/                                               30 files ·  448 MB
│   ├── raw_igac_field_survey/      19 gpkg 275 MB    one per department (national survey)
│   ├── raw_soilgrids_global/        5 tif   41 MB    clay, sand, silt, soc, bdod
│   └── processed/                   6 files 133 MB   soil_family/depth/drainage_igac.tif,
│                                                     merged gpkg, minibacia_soil_params.csv
│
├── 05_precipitation/                                      253 files ·  176 MB
│   ├── raw_dhime_conventional/    237 files 147 MB
│   │   ├── by_department/          98 csv, 20 departments  <- the consolidated working copy
│   │   ├── source_downloads_twill/ original DHIME zips
│   │   ├── source_downloads_omar/  original extracted folders
│   │   └── excluded_cordoba_x/     1 csv, parked — see Known issues
│   ├── raw_ideam_automatic/         3 files          auto network daily + stations
│   ├── station_catalogs/           11 files          station lists, coords, coord supplement
│   └── processed/                   2 csv  24 MB     precip_gauges_daily + _inventory
│                                                     (294 stations · 686,752 station-days · 2008–2018)
│
├── 06_discharge/                                           49 files ·  123 MB
│   ├── raw_dhime_twill/            33 files 120 MB   caudal_*.csv / .zip
│   ├── raw_dhime_omar/             12 zip     3 MB   OMAR_CAUDAL
│   └── processed/                   4 csv            stations_discharge(+coords),
│                                                     rating_curves, gauge_minibacia
│
├── 07_sediment/                                            27 files ·   32 MB
│   ├── raw_dhime/                  24 files  32 MB   ssc_<department>*.csv / .zip
│   ├── raw_misc/                    2 files          concentracion_diaria_santander.csv,
│   │                                                 DHIME bulk report zip
│   └── processed/                   1 csv            stations_sediment.csv
│
├── 08_basin_structure/                                      3 files ·    2 MB
│   └── processed/                   minibacias.csv, minibacias.tif, urh_fractions.csv
│                                    (8672 minibacias × 24 URH types)
│
└── 99_unsorted/                    <- EMPTY. Any file here means a routing gap.
```

---

## Provenance

- **IDEAM DHIME portal** (dhime.ideam.gov.co) — precipitation, discharge, suspended-sediment series.
  Downloaded by department, 2008–2018, split between two collaborators (TWILL: Cauca side;
  OMAR: Magdalena side incl. Boyacá, Cesar, Cundinamarca, Huila).
- **IGAC** — departmental soil surveys (UCS polygons + texture descriptions), 19 in-basin departments.
- **ISRIC SoilGrids** — 5 global rasters, re-downloaded on the corrected domain box.
- **Copernicus / ECMWF ERA5-Land** — tp, t2m, d2m, ssrd, u10, v10, sp (full Penman–Monteith set).
- **Copernicus DEM** COP90/COP30 via OpenTopography.
- **ESA WorldCover 10 m (2021 v200)** via Terrascope.

## Known issues carried over

1. **`regions.zip` in the precipitation source folder** — `src/organize_precip_regions.py` globs
   `*.zip` unconditionally, so re-running it would create a phantom `regionszip` department with 98
   duplicate CSVs. Guard the filename before re-running.
2. **`excluded_cordoba_x/`** — parked outside the working set by an underscore prefix. Córdoba has
   only 1 CSV, the thinnest of the 20 departments; confirm the exclusion was deliberate.
3. **ERA5 mosaic not yet run** — basin and strip files are both present and complete, but the
   `ext` mosaicked outputs do not exist yet (`src/mosaic_era5.py`).
4. **Missing values are blanks, not zeros**, in all IDEAM series.
5. **Gauges thin out in the high headwaters** — a data-availability limit of the basin, not a
   processing artefact.

## Note on `.gitkeep`

Seven `.gitkeep` files under `data/` are git plumbing, not data, and are deliberately not copied.
That is the only difference between `data/` (673 files) and `data_Final/` (666 files).
