"""Downloaders for the static and gridded inputs: DEM, soil, land cover, ERA5,
CHIRPS.

Each function is a thin, resumable wrapper around a public source. They are kept
in one module because they share one hard constraint: **disk**. A 3-arcsec DEM
plus SoilGrids plus two years of ERA5 over Colombia is tens of gigabytes.
:func:`estimate_disk_requirements` prints the budget before anything downloads.

Sources
-------
DEM         MERIT Hydro (Yamazaki et al. 2019) -- hydrologically conditioned,
            3 arcsec. Preferred over raw SRTM for a basin this size: SRTM's
            Andean voids and vegetation bias create sinks that survive filling
            and become fake lakes in the routing. HydroSHEDS is the fallback.
Soil        ISRIC SoilGrids v2 (250 m) clay/silt/sand/organic carbon, via WCS.
Land cover  ESA WorldCover 2021 (10 m) via the Planetary Computer STAC.
Climate     ERA5 single levels via the Copernicus CDS API.
Rainfall    CHIRPS v2 daily (0.05 deg) -- the gap-filler for the sparse IDEAM
            gauge network, and the reason the model can run at all in the
            eastern plains.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger("mgbsed.datasets")

MERIT_INFO = "https://hydro.iis.u-tokyo.ac.jp/~yamadai/MERIT_Hydro/"
HYDROSHEDS_BASE = "https://data.hydrosheds.org/file/hydrosheds-v1-dir"
SOILGRIDS_WCS = "https://maps.isric.org/mapserv"
CHIRPS_BASE = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/netcdf/p05"
PLANETARY_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


# ---------------------------------------------------------------------------
# disk budget -- read this before downloading anything
# ---------------------------------------------------------------------------


@dataclass
class DiskEstimate:
    dem_gb: float
    soil_gb: float
    landcover_gb: float
    era5_gb: float
    chirps_gb: float
    imagery_gb: float

    @property
    def total_gb(self) -> float:
        return (self.dem_gb + self.soil_gb + self.landcover_gb
                + self.era5_gb + self.chirps_gb + self.imagery_gb)

    def __str__(self) -> str:
        return (
            "Estimated raw-data footprint\n"
            f"  DEM (3 arcsec, basin bbox)        {self.dem_gb:6.1f} GB\n"
            f"  SoilGrids (4 vars x 3 depths)     {self.soil_gb:6.1f} GB\n"
            f"  ESA WorldCover 10 m               {self.landcover_gb:6.1f} GB\n"
            f"  ERA5 (7 vars, hourly, 3 years)    {self.era5_gb:6.1f} GB\n"
            f"  CHIRPS daily (3 years, clipped)   {self.chirps_gb:6.1f} GB\n"
            f"  Landsat-8/Sentinel-2 scenes       {self.imagery_gb:6.1f} GB\n"
            f"  {'-' * 42}\n"
            f"  TOTAL                             {self.total_gb:6.1f} GB\n"
            "\nIntermediate products (unit catchments, HRU rasters, forcing arrays)\n"
            "add roughly 30% more. Budget ~1.5x the total above."
        )


def estimate_disk_requirements(
    bbox: tuple[float, float, float, float] = (-78.0, 1.0, -71.0, 12.0),
    n_years: int = 3,
    n_scenes: int = 200,
) -> DiskEstimate:
    """Rough disk budget for the Magdalena setup.

    ``bbox`` is ``(lon_min, lat_min, lon_max, lat_max)``. Deliberately
    conservative -- it is far cheaper to discover the requirement now than to
    fill the disk halfway through a download.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    deg2 = abs(lon_max - lon_min) * abs(lat_max - lat_min)

    # 3 arcsec = 1200 px/deg; float32; ~2.5x compression for DEM
    dem_px = deg2 * 1200 * 1200
    dem_gb = dem_px * 4 / 2.5 / 1e9

    # SoilGrids 250 m ~ 440 px/deg, int16, 4 variables x 3 depths
    soil_px = deg2 * 440 * 440
    soil_gb = soil_px * 2 * 12 / 2.0 / 1e9

    # WorldCover 10 m ~ 11100 px/deg, uint8, heavily compressible
    lc_px = deg2 * 11100 * 11100
    lc_gb = lc_px * 1 / 8.0 / 1e9

    # ERA5 0.25 deg, hourly, 7 variables, float32
    era5_cells = deg2 / (0.25 * 0.25)
    era5_gb = era5_cells * 24 * 365 * n_years * 7 * 4 / 2.0 / 1e9

    # CHIRPS 0.05 deg daily
    chirps_gb = (deg2 / 0.0025) * 365 * n_years * 4 / 2.0 / 1e9

    # Optical scenes: ~6 bands, ~120 MB per clipped scene
    imagery_gb = n_scenes * 0.12

    return DiskEstimate(dem_gb, soil_gb, lc_gb, era5_gb, chirps_gb, imagery_gb)


def check_free_space(path: str | Path, required_gb: float) -> None:
    """Raise before a download if there is not enough room.

    Failing fast beats a half-written GeoTIFF that silently poisons the terrain
    preprocessing.
    """
    import shutil

    free_gb = shutil.disk_usage(Path(path)).free / 1e9
    logger.info("free space at %s: %.1f GB (need ~%.1f GB)", path, free_gb, required_gb)
    if free_gb < required_gb:
        raise OSError(
            f"only {free_gb:.1f} GB free at {path}, need about {required_gb:.1f} GB. "
            "Free space or point data.*.path at an external drive."
        )


def _download(url: str, dest: Path, chunk: int = 1 << 20, resume: bool = True) -> Path:
    """Stream a URL to disk, resuming a partial file when the server allows it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {}
    mode = "wb"
    existing = 0

    if resume and dest.exists():
        existing = dest.stat().st_size
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    with requests.get(url, stream=True, headers=headers, timeout=300) as r:
        if r.status_code == 416:            # already complete
            logger.info("%s already complete", dest.name)
            return dest
        if existing and r.status_code != 206:
            logger.info("server ignored the range request; restarting %s", dest.name)
            mode, existing = "wb", 0
        r.raise_for_status()

        total = int(r.headers.get("Content-Length", 0)) + existing
        done = existing
        with open(dest, mode) as fh:
            for block in r.iter_content(chunk_size=chunk):
                fh.write(block)
                done += len(block)
                if total and done % (50 * chunk) < chunk:
                    logger.info("  %s %.0f%%", dest.name, 100.0 * done / total)

    logger.info("downloaded %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


# ---------------------------------------------------------------------------
# DEM
# ---------------------------------------------------------------------------


def merit_hydro_tiles(bbox: tuple[float, float, float, float]) -> list[str]:
    """MERIT Hydro tile names covering a bounding box.

    Tiles are 5x5 degrees, named like ``n05w075``. Registration is required to
    download them (free, academic); this function only tells you which tiles you
    need. See :data:`MERIT_INFO`.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    tiles = []
    for lat in range(int(np.floor(lat_min / 5) * 5), int(np.ceil(lat_max / 5) * 5), 5):
        for lon in range(int(np.floor(lon_min / 5) * 5), int(np.ceil(lon_max / 5) * 5), 5):
            ns = "n" if lat >= 0 else "s"
            ew = "e" if lon >= 0 else "w"
            tiles.append(f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}")
    return tiles


# Copernicus DEM on AWS Open Data -- no registration, no token, direct HTTP.
# Verified working 2026-07. Tile naming is
#   Copernicus_DSM_COG_<res>_<NS><lat>_00_<EW><lon>_00_DEM
# with res = 10 for the 30 m product and 30 for the 90 m product, and lat/lon the
# SOUTH-WEST corner of a 1x1 degree tile.
COPERNICUS_DEM = {
    30: ("https://copernicus-dem-30m.s3.amazonaws.com", "10"),   # 30 m,  ~46 MB/tile
    90: ("https://copernicus-dem-90m.s3.amazonaws.com", "30"),   # 90 m, ~5.5 MB/tile
}


def copernicus_dem_tile_name(lat: int, lon: int, resolution_m: int = 90) -> str:
    """Tile name for the 1x1 degree cell whose south-west corner is (lat, lon)."""
    if resolution_m not in COPERNICUS_DEM:
        raise ValueError(f"resolution must be 30 or 90, got {resolution_m}")
    _, res_code = COPERNICUS_DEM[resolution_m]
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_{res_code}_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def download_copernicus_dem(
    bbox: tuple[float, float, float, float],
    dest_dir: str | Path = "data/raw/dem",
    resolution_m: int = 90,
    skip_missing: bool = True,
) -> list[Path]:
    """Download Copernicus DEM tiles covering ``bbox`` = (lon_min, lat_min, lon_max, lat_max).

    Chosen over HydroSHEDS and MERIT because it is the only high-quality global DEM
    that is directly downloadable with no registration -- HydroSHEDS retired its
    direct file URLs and MERIT requires an approved account.

    Use ``resolution_m=90`` for a basin the size of the Magdalena: it matches the
    SRTM-90m setup of the paper, and the 30 m product would be ~8x the volume for
    detail the unit-catchment discretisation cannot use anyway.

    Ocean tiles legitimately do not exist, so 404s are skipped by default rather
    than treated as failures -- a coastal basin will always miss some.

    IMPORTANT: Copernicus DEM is a raw surface model, **not** hydrologically
    conditioned. Unlike HydroSHEDS it still contains sinks and flat areas, so
    :func:`mgbsed.preprocess.terrain.condition_dem` (pit filling, flat resolution)
    must be run before flow routing. Skipping that step produces rivers that
    dead-end in fake lakes.
    """
    import math

    lon_min, lat_min, lon_max, lat_max = bbox
    base, _ = COPERNICUS_DEM[resolution_m]
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    lats = range(int(math.floor(lat_min)), int(math.ceil(lat_max)))
    lons = range(int(math.floor(lon_min)), int(math.ceil(lon_max)))
    tiles = [(la, lo) for la in lats for lo in lons]

    per_tile_mb = 46.0 if resolution_m == 30 else 5.5
    logger.info(
        "%d tiles at %d m (~%.0f MB total)", len(tiles), resolution_m,
        len(tiles) * per_tile_mb,
    )
    check_free_space(dest_dir, len(tiles) * per_tile_mb / 1000.0 * 1.5)

    out: list[Path] = []
    missing = 0
    for i, (la, lo) in enumerate(tiles, start=1):
        name = copernicus_dem_tile_name(la, lo, resolution_m)
        dest = dest_dir / f"{name}.tif"
        if dest.exists() and dest.stat().st_size > 0:
            out.append(dest)
            continue

        url = f"{base}/{name}/{name}.tif"
        try:
            _download(url, dest, resume=False)
            out.append(dest)
        except Exception as exc:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            missing += 1
            if skip_missing:
                logger.debug("tile %s unavailable (likely ocean): %s", name, exc)
            else:
                raise
        if i % 10 == 0:
            logger.info("  %d/%d tiles processed, %d downloaded", i, len(tiles), len(out))

    logger.info(
        "Copernicus DEM: %d tiles downloaded, %d unavailable (ocean/void), %.0f MB on disk",
        len(out), missing, sum(p.stat().st_size for p in out) / 1e6,
    )
    if not out:
        raise RuntimeError(f"no DEM tiles could be downloaded for bbox {bbox}")
    return out


def merge_dem_tiles(
    tiles: list[Path],
    dest: str | Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> Path:
    """Mosaic DEM tiles into one GeoTIFF, optionally clipped to ``bbox``."""
    import rasterio
    from rasterio.merge import merge

    if not tiles:
        raise ValueError("no tiles to merge")

    srcs = [rasterio.open(p) for p in tiles]
    try:
        bounds = None
        if bbox is not None:
            lon_min, lat_min, lon_max, lat_max = bbox
            bounds = (lon_min, lat_min, lon_max, lat_max)
        mosaic, transform = merge(srcs, bounds=bounds)
        profile = srcs[0].profile.copy()
    finally:
        for s in srcs:
            s.close()

    profile.update(
        height=mosaic.shape[1], width=mosaic.shape[2], transform=transform,
        compress="deflate", tiled=True, predictor=2,
    )
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dest, "w", **profile) as dst:
        dst.write(mosaic)

    logger.info(
        "merged %d tiles -> %s (%d x %d, %.0f MB)",
        len(tiles), dest.name, mosaic.shape[2], mosaic.shape[1],
        dest.stat().st_size / 1e6,
    )
    return dest


def download_srtm(bbox: tuple[float, float, float, float], dest_dir: str | Path) -> Path:
    """Fetch and mosaic SRTM 3-arcsec via the ``elevation`` package.

    The fallback path when MERIT registration is not yet in place. Expect to spend
    real time on depression filling afterwards.
    """
    try:
        import elevation
    except ImportError as exc:  # pragma: no cover
        raise ImportError("download_srtm needs the 'elevation' package: pip install elevation") from exc

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / "srtm_mosaic.tif"

    est = estimate_disk_requirements(bbox)
    check_free_space(dest_dir, est.dem_gb * 2.5)

    logger.info("downloading SRTM for bbox %s -- this takes a while", bbox)
    elevation.clip(bounds=bbox, output=str(out.resolve()), product="SRTM3")
    elevation.clean()
    return out


def download_hydrosheds_dir(region: str = "sa", resolution: str = "15s",
                            dest_dir: str | Path = "data/raw/dem") -> Path:
    """HydroSHEDS flow-direction grid for South America.

    Useful shortcut: HydroSHEDS ships an already-conditioned flow-direction
    raster, so the pit-filling step can be skipped entirely. At 15 arcsec (~450 m)
    it is coarse for hillslope erosion but perfectly adequate for the *routing*
    network -- a legitimate hybrid is HydroSHEDS for topology plus a finer DEM
    for slope and LS2D.
    """
    dest_dir = Path(dest_dir)
    fname = f"{region}_dir_{resolution}.zip"
    return _download(f"{HYDROSHEDS_BASE}/{fname}", dest_dir / fname)


# ---------------------------------------------------------------------------
# soil
# ---------------------------------------------------------------------------

SOILGRIDS_LAYERS = {
    "clay": "clay",      # g/kg -> divide by 10 for %
    "silt": "silt",
    "sand": "sand",
    "soc": "soc",        # dg/kg organic carbon -> see conversion note below
}


def download_soilgrids(
    bbox: tuple[float, float, float, float],
    dest_dir: str | Path = "data/raw/soil",
    variables: list[str] | None = None,
    depths: list[str] | None = None,
    resolution_m: int = 250,
) -> dict[str, Path]:
    """Download SoilGrids v2 layers by WCS for the basin bbox.

    Unit conversions you must not skip (SoilGrids ships integer-scaled values):

        clay/silt/sand   g/kg   -> percent:  value / 10
        soc              dg/kg  -> percent:  value / 100

    Getting these wrong feeds a nonsense composition into the EPIC erodibility
    equation, and K then silently scales the entire sediment budget.

    Returns ``{f"{variable}_{depth}": path}``.
    """
    variables = variables or list(SOILGRIDS_LAYERS)
    depths = depths or ["0-5cm", "5-15cm", "15-30cm"]
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    lon_min, lat_min, lon_max, lat_max = bbox
    out: dict[str, Path] = {}

    for var in variables:
        if var not in SOILGRIDS_LAYERS:
            raise ValueError(f"unknown SoilGrids variable {var!r}")
        for depth in depths:
            layer = f"{var}_{depth}_mean"
            dest = dest_dir / f"soilgrids_{layer}.tif"
            if dest.exists():
                logger.info("%s already present", dest.name)
                out[f"{var}_{depth}"] = dest
                continue

            params = {
                "map": f"/map/{var}.map",
                "SERVICE": "WCS",
                "VERSION": "2.0.1",
                "REQUEST": "GetCoverage",
                "COVERAGEID": layer,
                "FORMAT": "image/tiff",
                "SUBSET": [f"long({lon_min},{lon_max})", f"lat({lat_min},{lat_max})"],
                "SUBSETTINGCRS": "http://www.opengis.net/def/crs/EPSG/0/4326",
                "OUTPUTCRS": "http://www.opengis.net/def/crs/EPSG/0/4326",
            }
            logger.info("requesting SoilGrids %s", layer)
            r = requests.get(SOILGRIDS_WCS, params=params, timeout=600)
            r.raise_for_status()
            dest.write_bytes(r.content)
            out[f"{var}_{depth}"] = dest

    return out


def soilgrids_to_percent(array: np.ndarray, variable: str) -> np.ndarray:
    """Apply the SoilGrids integer scaling. See :func:`download_soilgrids`."""
    a = np.asarray(array, dtype=float)
    if variable in ("clay", "silt", "sand"):
        return a / 10.0
    if variable == "soc":
        return a / 100.0
    raise ValueError(f"no scaling rule for {variable!r}")


def depth_weighted_mean(
    layers: dict[str, np.ndarray], depths: list[str] | None = None
) -> np.ndarray:
    """Combine SoilGrids depth slices into one root-zone value.

    Weighted by slice thickness. MUSLE erodibility is a property of the surface
    soil, so the shallow layers should dominate -- the default 0-30 cm window
    already does that, but do not extend it to 2 m and expect sensible K.
    """
    thickness = {"0-5cm": 5.0, "5-15cm": 10.0, "15-30cm": 15.0,
                 "30-60cm": 30.0, "60-100cm": 40.0, "100-200cm": 100.0}
    depths = depths or list(layers)

    total_w = 0.0
    acc: np.ndarray | None = None
    for d in depths:
        if d not in layers:
            continue
        w = thickness.get(d)
        if w is None:
            raise ValueError(f"unknown depth label {d!r}")
        contrib = np.asarray(layers[d], dtype=float) * w
        acc = contrib if acc is None else acc + contrib
        total_w += w

    if acc is None or total_w == 0:
        raise ValueError("no usable depth layers supplied")
    return acc / total_w


# ---------------------------------------------------------------------------
# land cover
# ---------------------------------------------------------------------------


def download_worldcover(
    bbox: tuple[float, float, float, float],
    dest_dir: str | Path = "data/raw/landcover",
    year: int = 2021,
) -> list[Path]:
    """ESA WorldCover tiles for the bbox, via the Planetary Computer STAC.

    Caveat worth putting in the presentation: WorldCover exists only for 2020 and
    2021, but the simulation targets 2016-2017. Pasture expansion in the Middle
    Magdalena over that gap means the MUSLE C factor is biased -- toward more
    erosion than 2016 actually had. If a 2016-vintage Colombian land-cover map is
    available, prefer it and note the swap.
    """
    try:
        import planetary_computer
        import pystac_client
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "download_worldcover needs pystac-client and planetary-computer"
        ) from exc

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    catalog = pystac_client.Client.open(PLANETARY_STAC, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=["esa-worldcover"],
        bbox=list(bbox),
        datetime=f"{year}-01-01/{year}-12-31",
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"no WorldCover items found for {bbox} in {year}")

    logger.info("found %d WorldCover tiles", len(items))
    paths = []
    for item in items:
        asset = item.assets["map"]
        dest = dest_dir / f"worldcover_{year}_{item.id}.tif"
        if not dest.exists():
            _download(asset.href, dest)
        paths.append(dest)
    return paths


# ---------------------------------------------------------------------------
# ERA5
# ---------------------------------------------------------------------------


def download_era5(
    variables: list[str],
    years: list[int],
    area: list[float],
    dest_dir: str | Path = "data/raw/era5",
    dataset: str = "reanalysis-era5-single-levels",
) -> list[Path]:
    """Download ERA5 hourly single-level fields from the Copernicus CDS.

    Requires a CDS account and ``~/.cdsapirc``:

        url: https://cds.climate.copernicus.eu/api
        key: <your-key>

    ``area`` is ``[North, West, South, East]`` -- the CDS order, which is *not*
    the ``(lon_min, lat_min, lon_max, lat_max)`` order used elsewhere in this
    package. Getting it wrong returns a valid file for the wrong part of the
    world.

    One request per (variable, year) so a failure costs one file, not the set.
    Queue times of hours are normal.
    """
    try:
        import cdsapi
    except ImportError as exc:  # pragma: no cover
        raise ImportError("download_era5 needs cdsapi: pip install cdsapi") from exc

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()

    out = []
    for year in years:
        for var in variables:
            dest = dest_dir / f"era5_{var}_{year}.nc"
            if dest.exists():
                logger.info("%s already present", dest.name)
                out.append(dest)
                continue

            logger.info("requesting ERA5 %s %d (expect a queue)", var, year)
            client.retrieve(
                dataset,
                {
                    "product_type": ["reanalysis"],
                    "variable": [var],
                    "year": [str(year)],
                    "month": [f"{m:02d}" for m in range(1, 13)],
                    "day": [f"{d:02d}" for d in range(1, 32)],
                    "time": [f"{h:02d}:00" for h in range(24)],
                    "area": area,
                    "data_format": "netcdf",
                },
                str(dest),
            )
            out.append(dest)
    return out


def download_era5_multiyear(
    variables: list[str],
    years: list[int],
    area: list[float],
    dest_dir: str | Path = "data/raw/era5",
    dataset: str = "reanalysis-era5-single-levels",
) -> list[Path]:
    """One request per VARIABLE covering all years, instead of one per year.

    The CDS accepts a list of years in a single request, and the dominant cost is
    queue time, not transfer: a request waits 2-4 h and then downloads in under a
    minute. Asking for eight years at once therefore costs one wait instead of
    eight. For a 2009-2016 study period this is 6 requests rather than 48 --
    roughly a day instead of a week.

    The trade-off is granularity of failure. A failed multi-year request loses all
    its years, and the CDS enforces a per-request size limit, so very long periods
    or larger domains may be rejected outright; fall back to
    :func:`download_era5` then.

    Files are written as ``era5_<var>_<first>_<last>.nc``, a different naming
    scheme from the per-year files, so both can coexist in one directory.
    """
    try:
        import cdsapi
    except ImportError as exc:  # pragma: no cover
        raise ImportError("download_era5 needs cdsapi: pip install cdsapi") from exc

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()

    years = sorted(int(y) for y in years)
    out = []
    for var in variables:
        dest = dest_dir / f"era5_{var}_{years[0]}_{years[-1]}.nc"
        if dest.exists():
            logger.info("%s already present", dest.name)
            out.append(dest)
            continue

        logger.info(
            "requesting ERA5 %s for %d-%d in ONE request (expect a long queue)",
            var, years[0], years[-1],
        )
        client.retrieve(
            dataset,
            {
                "product_type": ["reanalysis"],
                "variable": [var],
                "year": [str(y) for y in years],
                "month": [f"{m:02d}" for m in range(1, 13)],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(24)],
                "area": area,
                "data_format": "netcdf",
            },
            str(dest),
        )
        size_mb = dest.stat().st_size / 1e6 if dest.exists() else 0.0
        logger.info("downloaded %s (%.0f MB)", dest.name, size_mb)
        out.append(dest)
    return out


def era5_to_daily(
    path: str | Path,
    variable: str,
    aggregation: str | None = None,
):
    """Aggregate an hourly ERA5 file to daily, with the right unit conversions.

    Conversions applied:
        total_precipitation                  m       -> mm    (x1000, summed)
        2m_temperature / dewpoint            K       -> degC  (-273.15, mean)
        surface_pressure                     Pa      -> kPa   (/1000, mean)
        surface_solar_radiation_downwards    J/m2    -> MJ/m2 (/1e6, summed)
        10m wind components                  m/s     -> m/s   (mean)

    ERA5 accumulations are *backward*-looking over the preceding hour, so the
    01:00 value on 2 January belongs to 1 January. Precipitation and radiation
    are shifted back one hour before resampling; skipping that shift smears every
    storm across a day boundary, which matters a lot when the erosion triggers
    key off a daily rainfall threshold.
    """
    import xarray as xr

    ds = xr.open_dataset(path)
    name = list(ds.data_vars)[0]
    da = ds[name]

    accumulated = variable in ("total_precipitation", "surface_solar_radiation_downwards")
    if accumulated:
        da = da.shift(time=-1)

    if aggregation is None:
        aggregation = "sum" if accumulated else "mean"

    daily = getattr(da.resample(time="1D"), aggregation)()

    if variable == "total_precipitation":
        daily = daily * 1000.0
        daily.attrs["units"] = "mm/day"
    elif variable in ("2m_temperature", "2m_dewpoint_temperature"):
        daily = daily - 273.15
        daily.attrs["units"] = "degC"
    elif variable == "surface_pressure":
        daily = daily / 1000.0
        daily.attrs["units"] = "kPa"
    elif variable == "surface_solar_radiation_downwards":
        daily = daily / 1.0e6
        daily.attrs["units"] = "MJ/m2/day"

    return daily


# ---------------------------------------------------------------------------
# CHIRPS
# ---------------------------------------------------------------------------


def download_chirps(
    years: list[int], dest_dir: str | Path = "data/raw/era5"
) -> list[Path]:
    """CHIRPS v2 daily global NetCDF, one file per year (~1.5 GB each).

    The recommended precipitation gap-filler for the Magdalena: it is
    satellite-plus-gauge, 0.05 degree, and reaches the eastern plains and upper
    Cauca where the IDEAM network is thin. Clip to the basin immediately after
    download -- see :func:`clip_to_bbox` -- and delete the global file.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for year in years:
        fname = f"chirps-v2.0.{year}.days_p05.nc"
        dest = dest_dir / fname
        if dest.exists():
            logger.info("%s already present", fname)
        else:
            check_free_space(dest_dir, 2.0)
            _download(f"{CHIRPS_BASE}/{fname}", dest)
        out.append(dest)
    return out


def clip_to_bbox(
    path: str | Path,
    bbox: tuple[float, float, float, float],
    dest: str | Path,
    lon_name: str = "longitude",
    lat_name: str = "latitude",
) -> Path:
    """Clip a NetCDF to the basin bbox and write a much smaller file."""
    import xarray as xr

    lon_min, lat_min, lon_max, lat_max = bbox
    ds = xr.open_dataset(path)

    if lon_name not in ds.coords:
        alt = {"lon", "x", "longitude"} & set(ds.coords)
        if not alt:
            raise KeyError(f"no longitude coordinate in {path}; coords={list(ds.coords)}")
        lon_name = alt.pop()
    if lat_name not in ds.coords:
        alt = {"lat", "y", "latitude"} & set(ds.coords)
        if not alt:
            raise KeyError(f"no latitude coordinate in {path}; coords={list(ds.coords)}")
        lat_name = alt.pop()

    # Latitude may be stored descending; slice accordingly.
    lat_vals = ds[lat_name].values
    lat_slice = (slice(lat_max, lat_min) if lat_vals[0] > lat_vals[-1]
                 else slice(lat_min, lat_max))

    clipped = ds.sel({lon_name: slice(lon_min, lon_max), lat_name: lat_slice})
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    clipped.to_netcdf(dest)
    logger.info(
        "clipped %s -> %s (%.1f MB)", Path(path).name, dest.name, dest.stat().st_size / 1e6
    )
    return dest


def sample_grid_at_points(
    data_array,
    lons: np.ndarray,
    lats: np.ndarray,
    method: str = "nearest",
) -> np.ndarray:
    """Sample a gridded DataArray at catchment centroids -> ``(n_time, n_cat)``.

    Used to turn CHIRPS/ERA5 grids into the fallback arrays that
    :func:`mgbsed.preprocess.forcing.interpolate_precipitation` needs.
    """
    import xarray as xr

    lon_name = next((c for c in ("longitude", "lon", "x") if c in data_array.coords), None)
    lat_name = next((c for c in ("latitude", "lat", "y") if c in data_array.coords), None)
    if lon_name is None or lat_name is None:
        raise KeyError(f"cannot find lon/lat coords in {list(data_array.coords)}")

    picked = data_array.sel(
        {
            lon_name: xr.DataArray(np.asarray(lons), dims="cat"),
            lat_name: xr.DataArray(np.asarray(lats), dims="cat"),
        },
        method=method,
    )
    return np.asarray(picked.transpose("time", "cat").values, dtype=float)


def enso_index(start: str, end: str, dest: str | Path | None = None) -> pd.Series:
    """Monthly Nino 3.4 anomaly, as an ML feature and an interpretation aid.

    2016-2017 is dominated by the tail of the very strong 2015-16 El Nino
    followed by weak La Nina conditions -- the single largest control on
    Magdalena discharge over the target period, and the reason the January-March
    2016 low-flow window is in the event list at all.

    Source: NOAA CPC ONI. Returns a monthly Series; resample to daily and
    forward-fill for use as a feature.
    """
    url = "https://psl.noaa.gov/data/correlation/nina34.anom.data"
    r = requests.get(url, timeout=60)
    r.raise_for_status()

    records = []
    for line in r.text.splitlines():
        parts = line.split()
        if len(parts) == 13 and parts[0].isdigit():
            year = int(parts[0])
            for month, value in enumerate(parts[1:], start=1):
                v = float(value)
                if v < -90:                      # sentinel for missing
                    continue
                records.append((pd.Timestamp(year=year, month=month, day=1), v))

    if not records:
        raise RuntimeError("could not parse the Nino 3.4 anomaly file")

    s = pd.Series(dict(records)).sort_index()
    s.index.name = "date"
    s.name = "nino34_anomaly"
    s = s.loc[pd.Timestamp(start) : pd.Timestamp(end)]

    if dest is not None:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(dest)
    return s
