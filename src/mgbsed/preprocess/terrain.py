"""DEM processing: unit catchments, river network and the LS2D factor.

Pipeline (mirroring what the MGB-SED QGIS plugin does with PySheds/TauDEM):

    fill depressions -> flow direction -> flow accumulation
      -> stream network at a threshold -> segment into unit catchments
      -> delineate each catchment -> reach length / slope / bed elevation
      -> hydraulic geometry -> floodplain level-volume-area curves
      -> slope + LS2D raster -> aggregate LS2D per unit catchment

Geospatial dependencies (``rasterio``, ``pysheds``) are imported lazily inside
the functions that need them, so the physics core stays importable in a bare
numpy environment.

The recommended DEM for a basin the size of the Magdalena is MERIT Hydro
(hydrologically corrected, 3 arcsec) rather than raw SRTM: SRTM voids in the
Andes and its vegetation bias in the Amazon-facing slopes produce spurious
sinks that survive filling and end up as fake lakes in the routing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..model.musle import aggregate_ls_to_catchments, ls_factor_2d

logger = logging.getLogger("mgbsed.terrain")

# D8 codes in ESRI convention, paired with (row, col) offsets: E, SE, S, SW, W,
# NW, N, NE. Row increases southward, matching raster order.
D8_CODES = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.int64)
D8_OFFSETS = np.array(
    [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)], dtype=np.int64
)

# pysheds takes its ``dirmap`` in compass order N, NE, E, SE, S, SW, W, NW --
# NOT in ascending-code order. Handing it ``tuple(D8_CODES)`` therefore declares
# N=1, NE=2, E=4 ..., which silently rotates every flow direction by two octants
# and produces cycles in the drainage graph. This tuple is the same ESRI codes
# re-ordered into the convention pysheds actually expects.
PYSHEDS_DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)


@dataclass
class TerrainProducts:
    """Everything the DEM step produces, in memory."""

    dem: np.ndarray
    flow_dir: np.ndarray
    flow_acc_cells: np.ndarray
    slope_rad: np.ndarray
    stream_mask: np.ndarray
    catchment_id: np.ndarray          # -1 outside the basin
    ls2d_raster: np.ndarray
    transform: object                 # rasterio Affine
    crs: object
    cell_size_m: float

    @property
    def n_catchments(self) -> int:
        return int(self.catchment_id.max()) + 1


# ---------------------------------------------------------------------------
# DEM conditioning and flow routing
# ---------------------------------------------------------------------------


def condition_dem(
    dem_path: str | Path,
    outlet_lon: float,
    outlet_lat: float,
    stream_threshold_cells: int = 500,
):
    """Fill, resolve flats, compute flow direction/accumulation and the basin mask.

    Returns a ``pysheds`` Grid plus the derived rasters. Kept as a thin wrapper
    so the heavy lifting stays in a maintained library rather than in our code.
    """
    try:
        from pysheds.grid import Grid
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "condition_dem needs pysheds: mamba install -c conda-forge pysheds"
        ) from exc

    # pysheds 0.5 still calls np.in1d, which numpy 2.0 removed in favour of the
    # identical np.isin. Shimming is preferable to pinning numpy<2 for the whole
    # project just to satisfy one call inside a dependency.
    if not hasattr(np, "in1d"):  # pragma: no cover - environment dependent
        np.in1d = np.isin

    grid = Grid.from_raster(str(dem_path))
    dem = grid.read_raster(str(dem_path))

    logger.info("filling pits and depressions")
    filled = grid.fill_pits(dem)
    filled = grid.fill_depressions(filled)
    inflated = grid.resolve_flats(filled)

    logger.info("computing flow direction and accumulation")
    fdir = grid.flowdir(inflated, dirmap=PYSHEDS_DIRMAP)
    acc = grid.accumulation(fdir, dirmap=PYSHEDS_DIRMAP)

    # Snap the configured outlet to a high-accumulation cell -- a coordinate
    # from a station list is never exactly on the modelled channel.
    x_snap, y_snap = grid.snap_to_mask(acc > stream_threshold_cells,
                                       (outlet_lon, outlet_lat))
    logger.info(
        "outlet snapped from (%.4f, %.4f) to (%.4f, %.4f)",
        outlet_lon, outlet_lat, float(x_snap), float(y_snap),
    )

    catch = grid.catchment(x=float(x_snap), y=float(y_snap), fdir=fdir,
                           dirmap=PYSHEDS_DIRMAP, xytype="coordinate")
    grid.clip_to(catch)

    return grid, {
        "dem": np.asarray(inflated),
        "flow_dir": np.asarray(fdir),
        "flow_acc": np.asarray(acc),
        "basin_mask": np.asarray(catch, dtype=bool),
        "outlet": (float(x_snap), float(y_snap)),
    }


def cell_size_metres(transform, latitude_deg: float) -> float:
    """Approximate cell size [m] for a geographic raster at a given latitude.

    A 3-arcsec MERIT cell is ~92 m in longitude at the equator but shrinks with
    ``cos(lat)``. For the Magdalena (1-12 N) the error from using a single mean
    latitude is under 2%, which is well inside the DEM's own uncertainty; but
    reproject to ``EPSG:3116`` before computing areas if precision matters.
    """
    import math

    deg_x = abs(transform.a)
    deg_y = abs(transform.e)
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(latitude_deg))
    return float(math.sqrt(deg_x * m_per_deg_lon * deg_y * m_per_deg_lat))


def slope_from_dem(
    dem: np.ndarray, cell_size_m: float, nodata: float = -9999.0
) -> np.ndarray:
    """Terrain slope [radians] by the Horn (3x3) method.

    Horn is used rather than a simple 2-cell difference because the LS factor is
    quadratic in ``sin(theta)``, so noise in the slope is amplified in the
    erosion estimate.
    """
    z = np.where(dem == nodata, np.nan, np.asarray(dem, dtype=float))
    pad = np.pad(z, 1, mode="edge")

    a, b, c = pad[:-2, :-2], pad[:-2, 1:-1], pad[:-2, 2:]
    d, _, f = pad[1:-1, :-2], pad[1:-1, 1:-1], pad[1:-1, 2:]
    g, h, i = pad[2:, :-2], pad[2:, 1:-1], pad[2:, 2:]

    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * cell_size_m)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8.0 * cell_size_m)

    slope = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    return np.nan_to_num(slope, nan=0.0)


def aspect_factor_from_dem(dem: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Directional term ``x = |sin(aspect)| + |cos(aspect)|`` for Desmet & Govers."""
    z = np.asarray(dem, dtype=float)
    pad = np.pad(z, 1, mode="edge")
    dzdx = (pad[1:-1, 2:] - pad[1:-1, :-2]) / (2.0 * cell_size_m)
    dzdy = (pad[2:, 1:-1] - pad[:-2, 1:-1]) / (2.0 * cell_size_m)
    aspect = np.arctan2(dzdy, -dzdx)
    return np.abs(np.sin(aspect)) + np.abs(np.cos(aspect))


# ---------------------------------------------------------------------------
# unit catchments
# ---------------------------------------------------------------------------


def delineate_unit_catchments(
    flow_dir: np.ndarray,
    flow_acc_cells: np.ndarray,
    basin_mask: np.ndarray,
    cell_area_m2: float,
    stream_threshold_cells: int = 500,
    target_area_km2: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment the stream network and assign every hillslope cell to a segment.

    Returns ``(catchment_id, downstream_id)``. ``catchment_id`` is ``-1`` outside
    the basin.

    Strategy: cut the stream network at confluences *and* wherever a segment
    would exceed ``target_area_km2``, then grow each segment's local catchment by
    walking every off-stream cell down its D8 path until it hits a stream cell.
    That is the same "unit catchment" concept MGB uses -- one reach, one
    incremental catchment, one HRU mixture.

    The maximum-area cut matters: without it, a long tributary-free reach on the
    lower Magdalena becomes a single 5,000 km2 unit catchment and the local
    inertial solver loses all spatial resolution exactly where the floodplain
    storage is largest.
    """
    stream = (flow_acc_cells >= stream_threshold_cells) & basin_mask
    if not stream.any():
        raise ValueError(
            f"no stream cells at threshold {stream_threshold_cells}; lower "
            "basin.stream_threshold_cells"
        )

    n_rows, n_cols = flow_dir.shape
    # Map each stream cell to its D8 downstream neighbour.
    next_flat = _d8_downstream_index(flow_dir, stream)

    # In-degree over the stream graph identifies confluences.
    stream_flat = np.flatnonzero(stream.ravel())
    in_degree = np.zeros(n_rows * n_cols, dtype=np.int32)
    valid_next = next_flat[stream_flat]
    np.add.at(in_degree, valid_next[valid_next >= 0], 1)

    # Break points: confluences (in-degree > 1) and headwaters (in-degree 0).
    break_cell = np.zeros(n_rows * n_cols, dtype=bool)
    break_cell[stream_flat[in_degree[stream_flat] != 1]] = True

    seg_id = np.full(n_rows * n_cols, -1, dtype=np.int64)
    max_cells = max(int(target_area_km2 * 1e6 / cell_area_m2), 1)

    # Walk downstream from every break point, opening a new segment there and
    # closing it at the next break point or at the area cap.
    next_seg = 0
    for start in stream_flat[break_cell[stream_flat]]:
        cell = int(start)
        count = 0
        current = next_seg
        next_seg += 1
        while cell >= 0 and seg_id[cell] == -1:
            seg_id[cell] = current
            count += 1
            nxt = int(next_flat[cell])
            if nxt < 0:
                break
            if break_cell[nxt] and seg_id[nxt] == -1:
                break                        # the next break point starts its own
            if count >= max_cells:
                current = next_seg           # area cap: start a new segment
                next_seg += 1
                count = 0
            cell = nxt

    if next_seg == 0:
        raise ValueError("segmentation produced no unit catchments")
    logger.info("segmented the network into %d unit catchments", next_seg)

    # Grow catchments: every non-stream basin cell inherits the segment of the
    # first stream cell on its downstream path.
    catchment = seg_id.copy()
    order = np.argsort(-flow_acc_cells.ravel())      # high accumulation first
    basin_flat = basin_mask.ravel()

    for cell in order:
        if not basin_flat[cell] or catchment[cell] != -1:
            continue
        path = []
        c = int(cell)
        # Follow the flow path until we reach a labelled cell or leave the basin.
        while c >= 0 and basin_flat[c] and catchment[c] == -1:
            path.append(c)
            c = int(next_flat[c])
            if len(path) > n_rows * n_cols:
                raise RuntimeError("cycle in the D8 flow direction raster")
        label = catchment[c] if (c >= 0 and basin_flat[c]) else -1
        for p in path:
            catchment[p] = label

    catchment_2d = catchment.reshape(n_rows, n_cols)
    catchment_2d = np.where(basin_mask, catchment_2d, -1)

    # Downstream topology: the segment of the cell just downstream of each
    # segment's outlet (its lowest, highest-accumulation stream cell).
    downstream = np.full(next_seg, -1, dtype=np.int64)
    acc_flat = flow_acc_cells.ravel()
    for s in range(next_seg):
        cells = np.flatnonzero(seg_id == s)
        if cells.size == 0:
            continue
        outlet_cell = cells[np.argmax(acc_flat[cells])]
        nxt = int(next_flat[outlet_cell])
        if nxt >= 0 and seg_id[nxt] != s:
            downstream[s] = seg_id[nxt]

    return catchment_2d, downstream


def _d8_downstream_index(flow_dir: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Flat index of each cell's D8 downstream neighbour; ``-1`` if it leaves
    the grid or has no direction."""
    n_rows, n_cols = flow_dir.shape
    out = np.full(n_rows * n_cols, -1, dtype=np.int64)

    rows, cols = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    for code, (dr, dc) in zip(D8_CODES, D8_OFFSETS, strict=True):
        sel = flow_dir == code
        if not sel.any():
            continue
        r_to = rows[sel] + dr
        c_to = cols[sel] + dc
        inside = (r_to >= 0) & (r_to < n_rows) & (c_to >= 0) & (c_to < n_cols)
        flat_from = (rows[sel] * n_cols + cols[sel])[inside]
        out[flat_from] = r_to[inside] * n_cols + c_to[inside]

    return out


def reach_geometry(
    catchment_id: np.ndarray,
    dem: np.ndarray,
    flow_acc_cells: np.ndarray,
    stream_mask: np.ndarray,
    cell_size_m: float,
    cell_area_m2: float,
    n_catchments: int,
    min_length_m: float | None = None,
) -> dict[str, np.ndarray]:
    """Per-reach length, slope, bed elevation and areas.

    Reach length counts the stream cells in the segment, weighting diagonal
    steps by sqrt(2). Slope is the elevation drop over that length, floored so
    the routing never divides by zero on the flat lower Magdalena.
    """
    cid = catchment_id.ravel()
    z = dem.ravel().astype(float)
    acc = flow_acc_cells.ravel()
    stream = stream_mask.ravel()

    length = np.zeros(n_catchments)
    slope = np.zeros(n_catchments)
    bed = np.zeros(n_catchments)
    area = np.zeros(n_catchments)
    up_area = np.zeros(n_catchments)

    valid = cid >= 0
    area = np.bincount(cid[valid], minlength=n_catchments) * cell_area_m2

    for s in range(n_catchments):
        cells = np.flatnonzero((cid == s) & stream)
        if cells.size == 0:
            # A segment whose stream cells were all reassigned: fall back to a
            # nominal single-cell reach so the network stays well formed.
            length[s] = cell_size_m
            slope[s] = 1e-4
            own = np.flatnonzero(cid == s)
            bed[s] = float(np.nanmin(z[own])) if own.size else 0.0
            up_area[s] = area[s]
            continue

        # Approximate the flow-path length; the 1.207 factor is the expected
        # length of a D8 step averaged over cardinal/diagonal directions.
        length[s] = max(cells.size * cell_size_m * 1.207, cell_size_m)
        z_cells = z[cells]
        drop = float(np.nanmax(z_cells) - np.nanmin(z_cells))
        slope[s] = max(drop / length[s], 1e-5)

        outlet_cell = cells[np.argmax(acc[cells])]
        bed[s] = float(z[outlet_cell])
        up_area[s] = float(acc[outlet_cell]) * cell_area_m2

    # Floor the reach length. A segment only a cell or two long is an artifact of
    # where the stream segmentation happened to cut, not a real river reach, but
    # it sets the GLOBAL routing timestep: the local-inertial CFL limit is
    # dt < L / sqrt(g*h), so one 275 m reach forced dt to 33 s while the median
    # 7.3 km reach tolerated 1,707 s -- a 5.5x cost on every run, and enough to
    # make calibration (tens of runs) infeasible. Reaches this short hold
    # negligible storage, so the floor costs accuracy nowhere it matters.
    if min_length_m is not None:
        n_floored = int((length < min_length_m).sum())
        if n_floored:
            logger.info(
                "floored %d of %d reach lengths to %.0f m (CFL timestep protection)",
                n_floored, n_catchments, min_length_m,
            )
            # Recompute slope on the floored length so drop/length stays consistent.
            short = length < min_length_m
            slope[short] = np.maximum(slope[short] * length[short] / min_length_m, 1e-5)
            length[short] = min_length_m

    return {
        "length_m": length,
        "slope": slope,
        "bed_elevation_m": bed,
        "area_m2": area,
        "upstream_area_m2": np.maximum(up_area, area),
    }


# ---------------------------------------------------------------------------
# floodplain level-volume-area curves
# ---------------------------------------------------------------------------


def floodplain_curves(
    catchment_id: np.ndarray,
    dem: np.ndarray,
    bed_elevation_m: np.ndarray,
    channel_width_m: np.ndarray,
    channel_depth_m: np.ndarray,
    reach_length_m: np.ndarray,
    cell_area_m2: float,
    n_levels: int = 20,
    max_stage_m: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build level-volume-area curves per reach from DEM cell elevations.

    For each reach, and for a ladder of stages above the bed, the flooded area is
    the area of catchment cells lower than that stage and the storage volume is
    the integral of (stage - cell elevation) over those cells, plus the channel
    prism.

    This is the standard MGB "storage area" representation of a floodplain: no
    lateral momentum, just a stage-dependent reservoir attached to the reach. It
    is what produces the peak attenuation the paper attributes to the Jacui
    floodplains -- and in the Magdalena the Depresion Momposina is a far larger
    version of exactly this, so ``max_stage_m`` must be generous enough to
    contain it.

    Returns ``(level_m, volume_m3, area_m2)``, each ``(n_reaches, n_levels)``,
    with ``level_m`` measured as depth above the reach bed.
    """
    n = len(bed_elevation_m)
    cid = catchment_id.ravel()
    z = dem.ravel().astype(float)

    levels = np.zeros((n, n_levels))
    volumes = np.zeros((n, n_levels))
    areas = np.zeros((n, n_levels))

    for s in range(n):
        cells = np.flatnonzero(cid == s)
        stage_ladder = np.linspace(0.0, max_stage_m, n_levels)
        levels[s] = stage_ladder

        channel_area = channel_width_m[s] * reach_length_m[s]
        if cells.size == 0:
            areas[s] = channel_area
            volumes[s] = stage_ladder * channel_area
            continue

        z_cells = z[cells]
        z_cells = z_cells[np.isfinite(z_cells)]
        if z_cells.size == 0:
            areas[s] = channel_area
            volumes[s] = stage_ladder * channel_area
            continue

        z_ref = bed_elevation_m[s] + channel_depth_m[s]   # bankfull water surface
        for k, stage in enumerate(stage_ladder):
            wse = bed_elevation_m[s] + stage
            # Channel prism up to bankfull, then the DEM-derived floodplain.
            v_channel = min(stage, channel_depth_m[s]) * channel_area
            if wse <= z_ref:
                areas[s, k] = channel_area
                volumes[s, k] = v_channel
                continue
            wet = z_cells < wse
            a_flood = float(wet.sum()) * cell_area_m2
            v_flood = float(np.sum(wse - z_cells[wet])) * cell_area_m2
            areas[s, k] = max(a_flood, channel_area)
            volumes[s, k] = v_channel + max(v_flood, 0.0)

        # The curve must be strictly increasing for batch_interp to invert it.
        volumes[s] = np.maximum.accumulate(volumes[s])
        volumes[s] += np.arange(n_levels) * 1e-6
        areas[s] = np.maximum.accumulate(areas[s])

    return levels, volumes, areas


# ---------------------------------------------------------------------------
# LS2D
# ---------------------------------------------------------------------------


def compute_ls2d(
    products_flow_acc_cells: np.ndarray,
    slope_rad: np.ndarray,
    catchment_id: np.ndarray,
    cell_size_m: float,
    n_catchments: int,
    aspect_factor: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raster LS2D and **both** per-unit-catchment aggregates.

    Returns ``(ls_raster, ls_mean, ls_sum)``:

    * ``ls_mean`` -- the dimensionless O(1-30) factor that multiplies MUSLE
      Eq. (1). Pass this as ``BasinData.ls2d``.
    * ``ls_sum``  -- the summed aggregate the paper's Table 1 trigger thresholds
      are stated against. Pass this as ``BasinData.ls2d_trigger``.

    Both are returned deliberately, because using the sum in Eq. (1) inflates the
    sediment budget by three to four orders of magnitude while still producing
    output that looks superficially reasonable.
    """
    acc_m2 = np.asarray(products_flow_acc_cells, dtype=float) * cell_size_m**2
    ls = ls_factor_2d(acc_m2, cell_size_m, slope_rad, aspect_factor)
    ls = np.where(catchment_id >= 0, ls, 0.0)

    ls_mean = aggregate_ls_to_catchments(ls, catchment_id, n_catchments, "mean")
    ls_sum = aggregate_ls_to_catchments(ls, catchment_id, n_catchments, "sum")

    logger.info(
        "LS2D mean per catchment: min %.2f, median %.2f, max %.2f  (Eq. 1 multiplier)",
        ls_mean.min(), np.median(ls_mean), ls_mean.max(),
    )
    logger.info(
        "LS2D sum  per catchment: min %.0f, median %.0f, max %.0f  (trigger thresholds)",
        ls_sum.min(), np.median(ls_sum), ls_sum.max(),
    )
    if np.median(ls_mean) > 200.0:
        logger.warning(
            "median mean-LS2D is %.0f, far above the usual USLE range -- check the DEM "
            "units and the slope computation before using it in Eq. (1)",
            np.median(ls_mean),
        )
    return ls, ls_mean, ls_sum


def catchment_centroids(
    catchment_id: np.ndarray, transform, n_catchments: int
) -> tuple[np.ndarray, np.ndarray]:
    """Centroid lon/lat of each unit catchment, for the IDW interpolation."""
    rows, cols = np.nonzero(catchment_id >= 0)
    ids = catchment_id[rows, cols]

    counts = np.bincount(ids, minlength=n_catchments).astype(float)
    counts[counts == 0] = np.nan
    mean_col = np.bincount(ids, weights=cols, minlength=n_catchments) / counts
    mean_row = np.bincount(ids, weights=rows, minlength=n_catchments) / counts

    # Affine: x = a*col + b*row + c ; y = d*col + e*row + f (cell centres)
    lon = transform.a * (mean_col + 0.5) + transform.b * (mean_row + 0.5) + transform.c
    lat = transform.d * (mean_col + 0.5) + transform.e * (mean_row + 0.5) + transform.f
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


def snap_stations_to_reaches(
    station_lonlat: dict[str, tuple[float, float]],
    catchment_id: np.ndarray,
    flow_acc_cells: np.ndarray,
    transform,
    search_radius_cells: int = 5,
    stream_threshold_cells: int = 500,
    tie_tolerance_cells: float = 1.5,
    trunk_radius_cells: float = 3.0,
    expected_area_km2: dict[str, float] | None = None,
    cell_area_km2: float | None = None,
) -> dict[str, int]:
    """Map each gauge to the unit catchment whose reach it sits on.

    Snapping must move the gauge off hillslope cells -- catalogue coordinates are
    routinely 1-3 cells from the modelled channel, and a hillslope cell would
    compare a 250,000 km2 gauge against a 100 km2 headwater.

    Strategy, in order of preference:

    1. If ``expected_area_km2`` gives a value for the station, take the channel
       cell whose accumulated area best matches it. This is the only rule that
       works where the gauge is far from the modelled channel -- the Magdalena at
       Barrancabermeja meanders enough that D8 puts the channel 4.5 km from the
       catalogue coordinate, and no distance-based rule can prefer it over a
       creek 2 cells away without also breaking tributary gauges.
    2. Otherwise, within ``trunk_radius_cells`` take the LARGEST channel.
    3. Otherwise widen to ``search_radius_cells`` and take the NEAREST.

    Returns ``{station_code: catchment_index}``; codes that fall outside the
    basin are omitted (and logged).
    """
    import rasterio.transform as rt

    out: dict[str, int] = {}
    n_rows, n_cols = catchment_id.shape

    for code, (lon, lat) in station_lonlat.items():
        row, col = rt.rowcol(transform, lon, lat)
        row, col = int(row), int(col)
        if not (0 <= row < n_rows and 0 <= col < n_cols):
            logger.warning("station %s at (%.4f, %.4f) is outside the DEM", code, lon, lat)
            continue

        r0, r1 = max(row - search_radius_cells, 0), min(row + search_radius_cells + 1, n_rows)
        c0, c1 = max(col - search_radius_cells, 0), min(col + search_radius_cells + 1, n_cols)
        window_acc = flow_acc_cells[r0:r1, c0:c1]
        window_cid = catchment_id[r0:r1, c0:c1]

        in_basin = window_cid >= 0
        if not in_basin.any():
            logger.warning("station %s is outside the delineated basin", code)
            continue

        rr, cc = np.mgrid[r0:r1, c0:c1]
        dist = np.hypot(rr - row, cc - col)

        channels = in_basin & (window_acc >= stream_threshold_cells)
        if not channels.any():
            # Headwater gauge above the stream threshold: fall back to the whole
            # in-basin window rather than dropping the station.
            logger.warning(
                "station %s has no channel cell within %d cells; using nearest "
                "in-basin cell", code, search_radius_cells,
            )
            channels = in_basin

        # Two stages, in this order:
        #
        #  1. Within a TIGHT radius, take the LARGEST channel. A gauge on a trunk
        #     sits within a cell or two of it, and inside that radius no other
        #     river is reachable, so "largest" cannot cross watercourses.
        #  2. Only if no channel is that close, widen out and take the NEAREST.
        #
        # Neither rule alone works. Largest-in-a-wide-window put Paila La (Rio
        # Tapias, ~180 km2) onto the Cauca 4 km away. Nearest-anywhere put
        # Barrancabermeja on a 4,081 km2 tributary instead of the 156,000 km2
        # Magdalena two cells away -- at 184 m the 500-cell stream threshold is
        # only 17 km2, so small tributaries qualify as channels and win on
        # distance. Trunk-first-then-nearest resolves both.
        want = (expected_area_km2 or {}).get(code)
        if want and cell_area_km2:
            # Match on log area: the candidates span orders of magnitude, so an
            # absolute difference would be dominated by the largest one.
            area_km2 = np.where(channels, window_acc * cell_area_km2, np.nan)
            score = np.abs(np.log(np.maximum(area_km2, 1e-9) / want))
            score = np.where(channels, score, np.inf)
            k = np.unravel_index(np.argmin(score), score.shape)
            cid = int(window_cid[k])
            out[code] = cid
            logger.info(
                "station %s -> catchment %d by expected area (%.0f km2 wanted, "
                "%.0f km2 found, %.1f cells away)",
                code, cid, want, float(area_km2[k]),
                float(np.hypot(r0 + k[0] - row, c0 + k[1] - col)),
            )
            continue

        tight = channels & (dist <= trunk_radius_cells)
        if tight.any():
            masked = np.where(tight, window_acc, -1)
        else:
            d_min = float(dist[channels].min())
            near = channels & (dist <= d_min + tie_tolerance_cells)
            masked = np.where(near, window_acc, -1)
        k = np.unravel_index(np.argmax(masked), masked.shape)
        cid = int(window_cid[k])
        out[code] = cid
        moved = np.hypot(r0 + k[0] - row, c0 + k[1] - col)
        logger.info(
            "station %s -> catchment %d (snapped %.1f cells, upstream %.0f cells)",
            code, cid, moved, float(window_acc[k]),
        )

    return out
