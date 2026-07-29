"""Hydro-sedimentological Response Units (HRUsed).

Rossoni & Fan (2023) showed that combining soil texture with land cover into
"HRUsed" gives better hydro-sedimentological calibration than hydrological HRUs
alone, and the paper adopted their 12-class discretisation:

    3 soil texture classes  x  4 land-cover groups  =  12 HRUsed

    texture: sandy (0-15% clay), medium (15-35%), clayey (>35%)
    cover:   forest/wetland, grassland, cropland/urban/bare, water

Texture also fixes the MUSLE erodibility K and the clay/silt split of the eroded
material, so the same classification drives both the water balance and the
sediment budget. That coupling is the point of HRUsed.

Data sources for the Magdalena (Brazilian equivalents in brackets):
  texture     ISRIC SoilGrids 250 m clay/silt/sand      [IBGE 1:2.5M]
  cover       ESA WorldCover 10 m                        [ESA GlobCover 2009]

A caveat worth stating in the presentation: WorldCover is 2020/2021 and SoilGrids
is a static product, but the target period is 2016-2017. Land cover in the
Magdalena changed measurably over that gap (pasture expansion in the Middle
Magdalena), so C-factor error is a real, unquantified uncertainty. If a
2016-vintage map is available, use it.
"""

from __future__ import annotations

import logging

import numpy as np

from ..model.musle import erodibility_sharpley_williams

logger = logging.getLogger("mgbsed.hru")

TEXTURE_CLASSES = ("sandy", "medium", "clayey")
COVER_GROUPS = ("forest_wetland", "grassland", "cropland_urban_bare", "water")

# ESA WorldCover 2021 class codes -> our four cover groups.
WORLDCOVER_TO_GROUP = {
    10: "forest_wetland",        # tree cover
    20: "grassland",             # shrubland
    30: "grassland",             # grassland
    40: "cropland_urban_bare",   # cropland
    50: "cropland_urban_bare",   # built-up
    60: "cropland_urban_bare",   # bare / sparse vegetation
    70: "cropland_urban_bare",   # snow and ice (negligible; paramos only)
    80: "water",                 # permanent water bodies
    90: "forest_wetland",        # herbaceous wetland
    95: "forest_wetland",        # mangroves
    100: "grassland",            # moss and lichen
}

# ESA GlobCover 2009 codes, for reproducing the paper's exact land-cover input.
GLOBCOVER_TO_GROUP = {
    11: "cropland_urban_bare", 14: "cropland_urban_bare", 20: "cropland_urban_bare",
    30: "cropland_urban_bare", 40: "forest_wetland", 50: "forest_wetland",
    60: "forest_wetland", 70: "forest_wetland", 90: "forest_wetland",
    100: "forest_wetland", 110: "grassland", 120: "grassland",
    130: "grassland", 140: "grassland", 150: "cropland_urban_bare",
    160: "forest_wetland", 170: "forest_wetland", 180: "forest_wetland",
    190: "cropland_urban_bare", 200: "cropland_urban_bare",
    210: "water", 220: "cropland_urban_bare",
}


def hru_index(texture: str, cover: str) -> int:
    """Zero-based HRU index for a (texture, cover) pair.

    Ordering matches ``config/hru_params_magdalena.yaml``: texture-major, so
    ids 1-4 are sandy, 5-8 medium, 9-12 clayey.
    """
    if texture not in TEXTURE_CLASSES:
        raise ValueError(f"unknown texture {texture!r}; expected one of {TEXTURE_CLASSES}")
    if cover not in COVER_GROUPS:
        raise ValueError(f"unknown cover {cover!r}; expected one of {COVER_GROUPS}")
    return TEXTURE_CLASSES.index(texture) * len(COVER_GROUPS) + COVER_GROUPS.index(cover)


def hru_name(index: int) -> str:
    t, c = divmod(int(index), len(COVER_GROUPS))
    return f"{TEXTURE_CLASSES[t]}_{COVER_GROUPS[c]}"


def classify_texture(clay_pct: np.ndarray, texture_config: dict | None = None) -> np.ndarray:
    """Classify clay content into texture-class indices (0/1/2).

    Thresholds come from the config (defaults are the paper's: 15% and 35%).
    NaN clay is assigned to ``medium`` -- the majority class -- and counted, so a
    large gap-fill count shows up rather than silently biasing K.
    """
    cfg = texture_config or {}
    sandy_max = float(cfg.get("sandy", {}).get("clay_max", 15.0))
    medium_max = float(cfg.get("medium", {}).get("clay_max", 35.0))

    clay = np.asarray(clay_pct, dtype=float)
    n_nan = int(np.isnan(clay).sum())
    if n_nan:
        logger.warning("%d cells have no clay data; assigned to 'medium'", n_nan)

    out = np.ones(clay.shape, dtype=np.int8)          # default medium
    out[clay < sandy_max] = 0
    out[clay >= medium_max] = 2
    out[np.isnan(clay)] = 1
    return out


def classify_cover(cover_codes: np.ndarray, mapping: dict[int, str] | None = None) -> np.ndarray:
    """Map land-cover raster codes to cover-group indices (0..3).

    Unmapped codes go to ``grassland`` (the middling C factor of 0.02) and are
    reported. Assigning them to cropland instead would inflate erosion, and to
    forest would suppress it; either way the count needs to be visible.
    """
    table = mapping or WORLDCOVER_TO_GROUP
    codes = np.asarray(cover_codes)
    out = np.full(codes.shape, COVER_GROUPS.index("grassland"), dtype=np.int8)

    seen = set()
    for code, group in table.items():
        sel = codes == code
        if sel.any():
            out[sel] = COVER_GROUPS.index(group)
            seen.add(code)

    unmapped = set(np.unique(codes).tolist()) - seen
    if unmapped:
        logger.warning(
            "land-cover codes with no mapping, defaulted to grassland: %s",
            sorted(unmapped)[:20],
        )
    return out


def build_hru_fractions(
    catchment_id: np.ndarray,
    texture_class: np.ndarray,
    cover_class: np.ndarray,
    n_catchments: int,
) -> np.ndarray:
    """Area fraction of each of the 12 HRUs inside each unit catchment.

    Returns ``(n_catchments, 12)`` with rows summing to 1.

    A catchment with no valid cells at all (possible on the coast, where the DEM
    and the land-cover raster disagree about the shoreline) is assigned entirely
    to ``medium_grassland`` so downstream validation does not fail on a
    zero-sum row; the count is logged, and a non-trivial count means the input
    rasters need re-clipping.
    """
    cid = np.asarray(catchment_id).ravel()
    tex = np.asarray(texture_class).ravel()
    cov = np.asarray(cover_class).ravel()

    if not (cid.size == tex.size == cov.size):
        raise ValueError(
            f"rasters must be aligned and the same size: catchment {cid.size}, "
            f"texture {tex.size}, cover {cov.size}"
        )

    valid = (cid >= 0) & (cid < n_catchments) & (tex >= 0) & (cov >= 0)
    n_hru = len(TEXTURE_CLASSES) * len(COVER_GROUPS)

    hru = tex[valid].astype(np.int64) * len(COVER_GROUPS) + cov[valid].astype(np.int64)
    flat = cid[valid] * n_hru + hru
    counts = np.bincount(flat, minlength=n_catchments * n_hru).reshape(n_catchments, n_hru)

    totals = counts.sum(axis=1, keepdims=True)
    empty = (totals.ravel() == 0)
    if empty.any():
        logger.warning(
            "%d unit catchment(s) have no valid soil/cover cells; defaulted to "
            "medium_grassland", int(empty.sum()),
        )
        counts[empty, hru_index("medium", "grassland")] = 1
        totals = counts.sum(axis=1, keepdims=True)

    fractions = counts / totals
    # Guard against float drift so BasinData's row-sum check passes.
    fractions = fractions / fractions.sum(axis=1, keepdims=True)
    return fractions


def build_k_factor(
    catchment_id: np.ndarray,
    texture_class: np.ndarray,
    cover_class: np.ndarray,
    sand_pct: np.ndarray,
    silt_pct: np.ndarray,
    clay_pct: np.ndarray,
    organic_carbon_pct: np.ndarray,
    n_catchments: int,
) -> np.ndarray:
    """Mean MUSLE erodibility K per (catchment, HRU).

    K is computed cell-by-cell from the actual SoilGrids composition and then
    averaged within each (catchment, HRU) bin -- rather than from one
    representative composition per texture class. That keeps the real spatial
    variation in erodibility inside a texture class, which in the Andean
    headwaters is substantial.

    Bins with no cells inherit the catchment's area-weighted mean K, and if a
    whole catchment is empty, the basin mean.
    """
    cid = np.asarray(catchment_id).ravel()
    tex = np.asarray(texture_class).ravel()
    cov = np.asarray(cover_class).ravel()

    k_cell = erodibility_sharpley_williams(
        np.asarray(sand_pct).ravel(),
        np.asarray(silt_pct).ravel(),
        np.asarray(clay_pct).ravel(),
        np.asarray(organic_carbon_pct).ravel(),
    )

    valid = (
        (cid >= 0) & (cid < n_catchments) & (tex >= 0) & (cov >= 0) & np.isfinite(k_cell)
    )
    n_hru = len(TEXTURE_CLASSES) * len(COVER_GROUPS)

    hru = tex[valid].astype(np.int64) * len(COVER_GROUPS) + cov[valid].astype(np.int64)
    flat = cid[valid] * n_hru + hru

    sums = np.bincount(flat, weights=k_cell[valid], minlength=n_catchments * n_hru)
    counts = np.bincount(flat, minlength=n_catchments * n_hru)

    sums = sums.reshape(n_catchments, n_hru)
    counts = counts.reshape(n_catchments, n_hru)

    basin_mean = float(k_cell[valid].mean()) if valid.any() else 0.03
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    cat_mean = np.nansum(sums, axis=1) / np.maximum(counts.sum(axis=1), 1)
    cat_mean = np.where(counts.sum(axis=1) > 0, cat_mean, basin_mean)
    k = np.where(np.isnan(k), cat_mean[:, None], k)

    logger.info(
        "K factor: basin mean %.4f, range %.4f-%.4f", basin_mean, np.nanmin(k), np.nanmax(k)
    )
    return k


def build_particle_fractions(
    hru_fraction: np.ndarray,
    texture_fractions: dict[str, dict[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Clay and silt fractions of the eroded material per (catchment, HRU).

    Driven purely by the HRU's texture class, from ``texture_fractions`` in the
    HRU config. Returns ``(clay_fraction, silt_fraction)``, both shaped like
    ``hru_fraction``.

    Note these are fractions of the *eroded mass*, not of the soil: the sand
    remainder is dropped from suspended transport (see
    :func:`mgbsed.model.musle.split_into_classes`), so clay + silt < 1 by design.
    """
    n_cat, n_hru = np.shape(hru_fraction)
    expected = len(TEXTURE_CLASSES) * len(COVER_GROUPS)
    if n_hru != expected:
        raise ValueError(f"expected {expected} HRUs, got {n_hru}")

    clay = np.zeros((n_cat, n_hru))
    silt = np.zeros((n_cat, n_hru))

    for t_i, texture in enumerate(TEXTURE_CLASSES):
        spec = texture_fractions.get(texture)
        if spec is None:
            raise ValueError(f"texture_fractions is missing an entry for {texture!r}")
        c = float(spec["clay"])
        s = float(spec["silt"])
        if c + s > 1.0 + 1e-9:
            raise ValueError(f"{texture}: clay + silt = {c + s:.3f} exceeds 1")
        for c_i in range(len(COVER_GROUPS)):
            j = t_i * len(COVER_GROUPS) + c_i
            clay[:, j] = c
            silt[:, j] = s

    return clay, silt


def summarise(hru_fraction: np.ndarray, area_m2: np.ndarray):
    """Basin-wide HRU composition table -- a sanity check worth eyeballing.

    Returns a pandas DataFrame; if the composition looks nothing like the known
    land cover of the basin, the rasters are misaligned.
    """
    import pandas as pd

    area = np.asarray(area_m2, dtype=float)
    hru_area = (np.asarray(hru_fraction, dtype=float) * area[:, None]).sum(axis=0)
    total = hru_area.sum()

    rows = []
    for j, a in enumerate(hru_area):
        t, c = divmod(j, len(COVER_GROUPS))
        rows.append({
            "hru_id": j + 1,
            "name": hru_name(j),
            "texture": TEXTURE_CLASSES[t],
            "cover": COVER_GROUPS[c],
            "area_km2": a * 1e-6,
            "area_pct": 100.0 * a / total if total > 0 else np.nan,
        })
    return pd.DataFrame(rows).sort_values("area_km2", ascending=False)
