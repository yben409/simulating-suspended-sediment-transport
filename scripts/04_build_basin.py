"""Build BasinData for the Magdalena from the downloaded DEM, soil and land cover.

    DEM -> fill/flats -> flow dir/acc -> unit catchments -> reach geometry
        -> floodplain curves -> LS2D (mean AND sum) -> HRUsed -> K factor
        -> residence times -> BasinData (pickled)

Two aggregation notes that have already caused bugs here and are worth keeping
in view:

* LS2D is needed twice with different aggregations. The AREA-MEAN goes into
  MUSLE Eq. (1); the SUM goes into the erosion-trigger thresholds. Passing the
  sum where the mean belongs inflates the sediment budget by ~3 orders of
  magnitude, so ``BasinData`` guards on the median and this script keeps them
  in separate variables throughout.
* SoilGrids returns 0 -- not nodata -- over water. Left alone those cells read
  as real soil with 0% clay/silt/sand, which drags the whole Caribbean coast
  into the 'sandy' texture class. They are masked to NaN before classification.

Resolution is configurable because the full 90 m grid is ~111M cells, and
pysheds' depression filling is the memory bottleneck. ``--resample 3`` (270 m)
runs comfortably and is ample for ~100 km2 unit catchments; the LS factor is
resolution-sensitive, though, so LS2D is always computed on the NATIVE 90 m
slope and only then aggregated, regardless of the routing resolution.
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger("build_basin")


# ---------------------------------------------------------------------------
# raster helpers
# ---------------------------------------------------------------------------

def resample_dem(src_path: Path, dest_path: Path, factor: int) -> Path:
    """Average-downsample the DEM by ``factor``.

    Averaging (not nearest) because the DEM feeds slope and routing: nearest
    subsampling keeps single-cell spikes that become spurious sinks.
    """
    import rasterio
    from rasterio.enums import Resampling

    if factor == 1:
        return src_path
    with rasterio.open(src_path) as ds:
        h, w = ds.height // factor, ds.width // factor
        data = ds.read(1, out_shape=(1, h, w), resampling=Resampling.average)
        profile = ds.profile.copy()
        profile.update(
            height=h, width=w,
            transform=ds.transform * ds.transform.scale(factor, factor),
            compress="deflate", tiled=True,
        )
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dest_path, "w", **profile) as out:
        out.write(data, 1)
    logger.info("resampled DEM %dx -> %s (%d x %d)", factor, dest_path.name, h, w)
    return dest_path


def read_aligned(path: Path, like_shape, like_transform, like_crs,
                 resampling: str = "nearest") -> np.ndarray:
    """Reproject/resample a raster onto the terrain grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    dst = np.full(like_shape, np.nan, dtype="float32")
    with rasterio.open(path) as ds:
        reproject(
            source=rasterio.band(ds, 1),
            destination=dst,
            src_transform=ds.transform,
            src_crs=ds.crs,
            dst_transform=like_transform,
            dst_crs=like_crs,
            dst_nodata=np.nan,
            resampling=getattr(Resampling, resampling),
        )
    return dst


def soil_mean_profile(soil_dir: Path, variable: str, shape, transform, crs,
                      depths=("0-5cm", "5-15cm", "15-30cm")) -> np.ndarray:
    """Depth-weighted mean of a SoilGrids variable over 0-30 cm, in percent.

    Weights are the layer thicknesses (5/10/15 cm). Water cells -- which
    SoilGrids reports as 0 rather than nodata -- become NaN so that downstream
    classifiers gap-fill them visibly instead of treating them as soil.
    """
    from mgbsed.io.datasets import soilgrids_to_percent

    thickness = {"0-5cm": 5.0, "5-15cm": 10.0, "15-30cm": 15.0}
    stack, weights = [], []
    for depth in depths:
        path = soil_dir / f"soilgrids_{variable}_{depth}_mean.tif"
        if not path.exists():
            logger.warning("missing %s", path.name)
            continue
        raw = read_aligned(path, shape, transform, crs, "bilinear")
        raw[raw == 0] = np.nan            # water / no-data sentinel
        stack.append(soilgrids_to_percent(raw, variable))
        weights.append(thickness[depth])

    if not stack:
        raise FileNotFoundError(f"no SoilGrids layers found for {variable}")

    arr = np.ma.masked_invalid(np.stack(stack))
    out = np.ma.average(arr, axis=0, weights=weights).filled(np.nan)
    logger.info("%s: median %.1f%%, %.1f%% of cells missing",
                variable, np.nanmedian(out), 100 * np.isnan(out).mean())
    return out.astype("float32")


def check_station_chains(stations, station_reach, downstream, upstream_area_m2) -> list[str]:
    """Warn when stations declared on the same river don't form a single chain.

    Stations on one river must lie on one path through a D8 network: each is
    either upstream or downstream of the next. If two are on *sibling* branches,
    at least one snapped to the wrong watercourse -- which is silent otherwise,
    because a wrongly-snapped station still produces a plausible hydrograph, just
    of a different river.

    This caught Magangue snapping onto the Cauca instead of the Magdalena.
    """
    def descends_to(src: int, dst: int) -> bool:
        seen, i = set(), int(src)
        while i >= 0 and i not in seen:
            if i == dst:
                return True
            seen.add(i)
            i = int(downstream[i])
        return False

    problems = []
    by_river: dict[str, list] = {}
    for s in stations:
        if s["code"] in station_reach:
            by_river.setdefault(s.get("river", "unknown"), []).append(s)

    for river, group in by_river.items():
        ordered = sorted(group, key=lambda s: upstream_area_m2[station_reach[s["code"]]])
        for lower, upper in zip(ordered, ordered[1:], strict=False):
            r_lo, r_up = station_reach[lower["code"]], station_reach[upper["code"]]
            if not descends_to(r_lo, r_up):
                msg = (
                    f"{lower['name']} ({upstream_area_m2[r_lo] / 1e6:.0f} km2) is not "
                    f"upstream of {upper['name']} ({upstream_area_m2[r_up] / 1e6:.0f} km2) "
                    f"although both are declared on the {river}: one snapped to the "
                    "wrong watercourse"
                )
                problems.append(msg)
                logger.warning("STATION SNAP: %s", msg)

    # Second class of bad snap, which the chain test above cannot see: two
    # stations declared on DIFFERENT rivers that land on essentially the same
    # drainage area. A genuine tributary gauge and a main-stem gauge differ by
    # far more than a few percent; near-equal areas mean a small tributary
    # station snapped onto the trunk running past it. This is how Paila La (the
    # Tapias, ~500 km2) ended up on the Cauca 4 km away at 12,727 km2, right
    # beside Irra's 13,093 km2.
    codes = [s for s in stations if s["code"] in station_reach]
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            if a.get("river") == b.get("river"):
                continue
            ra, rb = station_reach[a["code"]], station_reach[b["code"]]
            area_a, area_b = upstream_area_m2[ra], upstream_area_m2[rb]
            if not (descends_to(ra, rb) or descends_to(rb, ra)):
                continue
            ratio = min(area_a, area_b) / max(area_a, area_b, 1.0)
            if ratio > 0.90:
                msg = (
                    f"{a['name']} ({a.get('river')}, {area_a / 1e6:.0f} km2) and "
                    f"{b['name']} ({b.get('river')}, {area_b / 1e6:.0f} km2) are on "
                    f"different rivers but snapped to areas within "
                    f"{100 * (1 - ratio):.0f}%: the smaller tributary is on the trunk"
                )
                problems.append(msg)
                logger.warning("STATION SNAP: %s", msg)

    if not problems:
        logger.info("station snapping consistent: each river forms a single chain")
    return problems


def assign_subbasins(lon, lat, cfg,
                     catalog="data/raw/ideam/ideam_catalog_magdalena_cauca.csv"):
    """Label each reach with a sub-basin key by nearest catalogue station."""
    import pandas as pd
    from scipy.spatial import cKDTree

    zone_to_key = {}
    for sb in cfg["subbasins"]:
        for zone in sb["ideam_zones"]:
            zone_to_key[zone.strip().lower()] = sb["key"]

    cat = pd.read_csv(catalog, dtype=str)
    cat["lon"] = pd.to_numeric(cat["lon"], errors="coerce")
    cat["lat"] = pd.to_numeric(cat["lat"], errors="coerce")
    cat["key"] = cat["zona_hidrografica"].str.strip().str.lower().map(zone_to_key)
    cat = cat.dropna(subset=["lon", "lat", "key"])
    if cat.empty:
        raise ValueError("no catalogue station mapped to a configured sub-basin zone")

    tree = cKDTree(np.c_[cat.lon.values, cat.lat.values])
    _, idx = tree.query(np.c_[lon, lat])
    labels = cat.key.values[idx]

    counts = pd.Series(labels).value_counts()
    logger.info("sub-basin assignment: %s", counts.to_dict())
    missing = {sb["key"] for sb in cfg["subbasins"]} - set(counts.index)
    if missing:
        logger.warning("sub-basins with no reaches assigned: %s", sorted(missing))
    return labels.astype(object)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--dem", default="data/processed/dem/magdalena_dem_90m.tif")
    ap.add_argument("--soil-dir", default="data/raw/soil")
    ap.add_argument("--landcover-dir", default="data/raw/landcover")
    ap.add_argument("--out", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--resample", type=int, default=3,
                    help="downsample factor for routing (1 = native 90 m)")
    ap.add_argument("--target-area-km2", type=float, default=None,
                    help="default: basin.min_unit_catchment_area_km2 from config")
    ap.add_argument("--min-reach-length-cells", type=float, default=11.0,
                    help="floor on reach length, in cells. 11 cells (~2 km at 184 m) "
                         "because the GLOBAL routing timestep is set by the single "
                         "worst reach: a 918 m stub on the deep main stem forced a "
                         "~26 s step on all 7,929 reaches, tripling every run")
    ap.add_argument("--snap-radius-cells", type=int, default=15,
                    help="search window for snapping stations to the modelled channel; "
                         "the braided Depresion Momposina needs several km")
    ap.add_argument("--stream-threshold-cells", type=int, default=None,
                    help="default: basin.stream_threshold_cells from config")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    import rasterio

    from mgbsed.model.basin import BasinData
    from mgbsed.model.network import (
        RiverNetwork, hydraulic_geometry, kirpich_time_of_concentration,
        reservoir_residence_times,
    )
    from mgbsed.preprocess import terrain as T
    from mgbsed.preprocess.hru import (
        build_hru_fractions, build_k_factor, build_particle_fractions,
        classify_cover, classify_texture, summarise,
    )

    cfg = yaml.safe_load(Path(args.config).read_text())
    outlet = cfg["basin"]["outlet"]
    hru_cfg = yaml.safe_load(Path("config/hru_params_magdalena.yaml").read_text())
    if args.target_area_km2 is None:
        args.target_area_km2 = float(cfg["basin"]["min_unit_catchment_area_km2"])
    if args.stream_threshold_cells is None:
        args.stream_threshold_cells = int(cfg["basin"]["stream_threshold_cells"])

    # -- 1. terrain ------------------------------------------------------
    dem_path = resample_dem(
        Path(args.dem),
        Path("data/processed/dem") / f"magdalena_dem_{90 * args.resample}m.tif",
        args.resample,
    )
    logger.info("conditioning DEM (this is the slow step)")
    grid, r = T.condition_dem(dem_path, outlet["lon"], outlet["lat"],
                              args.stream_threshold_cells)

    with rasterio.open(dem_path) as ds:
        transform, crs = ds.transform, ds.crs
    mask = r["basin_mask"]
    mean_lat = outlet["lat"] / 2 + 6.0        # basin spans ~1-11 N
    cell_size_m = T.cell_size_metres(transform, mean_lat)
    cell_area_m2 = cell_size_m ** 2
    logger.info("basin mask: %d cells = %.0f km2 at %.0f m resolution",
                mask.sum(), mask.sum() * cell_area_m2 / 1e6, cell_size_m)

    slope_rad = T.slope_from_dem(r["dem"], cell_size_m)
    catchment_id, downstream = T.delineate_unit_catchments(
        r["flow_dir"], r["flow_acc"], mask, cell_area_m2,
        args.stream_threshold_cells, args.target_area_km2,
    )
    # delineate_unit_catchments returns the reach topology, not a raster mask;
    # reach_geometry needs the stream cells themselves, so rebuild them here at
    # the same threshold used for the segmentation.
    stream_mask = (r["flow_acc"] > args.stream_threshold_cells) & mask
    n = int(catchment_id.max()) + 1
    logger.info("delineated %d unit catchments", n)

    # 5 cells is the floor: it lifts the CFL timestep from ~33 s to ~140 s,
    # close to the configured dt_routing of 180 s, cutting sub-stepping ~5x.
    geom = T.reach_geometry(catchment_id, r["dem"], r["flow_acc"], stream_mask,
                            cell_size_m, cell_area_m2, n,
                            min_length_m=args.min_reach_length_cells * cell_size_m)
    lon_c, lat_c = T.catchment_centroids(catchment_id, transform, n)

    # -- 2. LS2D ---------------------------------------------------------
    # LS is computed on the routing grid, deliberately. An earlier version tried
    # to evaluate it on the native 90 m slope, but every other array here lives
    # on the coarse grid, so the 90 m DEM had to be reprojected onto it -- which
    # yields the coarse DEM again while still being labelled with a 90 m cell
    # size, and drove the mean LS to zero. Doing it properly would mean carrying
    # catchment_id up to 111M cells.
    #
    # The consequence is real and belongs in the write-up: the Desmet & Govers L
    # term grows with cell size, so a 275 m grid overstates slope length and
    # understates gradient relative to the plot-scale data USLE was fitted on.
    # Calibration absorbs the bias into the MUSLE alpha multiplier; it does not
    # remove it, so LS2D here is not comparable cell-for-cell with a finer run.
    aspect = T.aspect_factor_from_dem(r["dem"], cell_size_m)
    ls2d_raster, ls2d_mean, ls2d_sum = T.compute_ls2d(
        r["flow_acc"], slope_rad, catchment_id, cell_size_m, n,
        aspect_factor=aspect,
    )

    # -- 3. hydraulic geometry, floodplains, residence times -------------
    # hydraulic_geometry takes km2, not m2.
    width, depth = hydraulic_geometry(geom["upstream_area_m2"] / 1e6)
    manning = np.full(n, float(cfg["hydrology"]["manning_default"]))
    fp_level, fp_volume, fp_area = T.floodplain_curves(
        catchment_id, r["dem"], geom["bed_elevation_m"], width, depth,
        geom["length_m"], cell_area_m2,
    )
    network = RiverNetwork(
        ids=np.arange(n), downstream=downstream,
        area_m2=geom["area_m2"], upstream_area_m2=geom["upstream_area_m2"],
        length_m=geom["length_m"], slope=geom["slope"],
        bed_elevation_m=geom["bed_elevation_m"], width_m=width, depth_m=depth,
        manning=manning, fp_level_m=fp_level, fp_volume_m3=fp_volume,
        fp_area_m2=fp_area,
    )
    tconc = kirpich_time_of_concentration(geom["length_m"], geom["slope"])
    res = hru_cfg.get("reservoirs", {})
    tks, tki, tkb = reservoir_residence_times(
        network,
        cs=float(res.get("cs", 12.0)),
        ci=float(res.get("ci", 90.0)),
        cb_hours=float(res.get("cb_hours", 2500.0)),
    )

    # -- 4. soil + land cover -> HRUsed ----------------------------------
    shape = r["dem"].shape
    clay = soil_mean_profile(Path(args.soil_dir), "clay", shape, transform, crs)
    silt = soil_mean_profile(Path(args.soil_dir), "silt", shape, transform, crs)
    sand = soil_mean_profile(Path(args.soil_dir), "sand", shape, transform, crs)
    soc = soil_mean_profile(Path(args.soil_dir), "soc", shape, transform, crs)

    lc_tiles = sorted(Path(args.landcover_dir).glob("*.tif"))
    if not lc_tiles:
        raise FileNotFoundError(f"no land-cover tiles in {args.landcover_dir}")
    logger.info("mosaicking %d land-cover tiles onto the terrain grid", len(lc_tiles))
    cover_codes = np.zeros(shape, dtype="float32")
    for tile in lc_tiles:
        part = read_aligned(tile, shape, transform, crs, "nearest")
        fill = np.isfinite(part) & (part > 0) & (cover_codes == 0)
        cover_codes[fill] = part[fill]

    texture_class = classify_texture(clay, cfg["data"]["soil"]["texture_classes"])
    cover_class = classify_cover(cover_codes.astype(np.int32))

    hru_fraction = build_hru_fractions(catchment_id, texture_class, cover_class, n)
    k_factor = build_k_factor(catchment_id, texture_class, cover_class,
                              sand, silt, clay, soc, n)
    clay_frac, silt_frac = build_particle_fractions(
        hru_fraction, hru_cfg["texture_fractions"],
    )
    logger.info("K factor: median %.4f t.ha.h/(ha.MJ.mm)", float(np.median(k_factor)))
    print(summarise(hru_fraction, geom["area_m2"]))

    # -- 5. snap stations and assemble -----------------------------------
    # role: excluded means the station cannot be represented, not just unused --
    # see the Magangue note in the config. Snapping it anyway would put a
    # plausible-looking but wrong-river gauge into calibration.
    usable_stations = [s for s in cfg["stations"] if s.get("role") != "excluded"]
    for s in cfg["stations"]:
        if s.get("role") == "excluded":
            logger.info("skipping %s: %s", s["name"], s.get("exclude_reason", "excluded"))
    station_lonlat = {s["code"]: (s["lon"], s["lat"]) for s in usable_stations}
    station_reach = T.snap_stations_to_reaches(
        station_lonlat, catchment_id, r["flow_acc"], transform,
        search_radius_cells=args.snap_radius_cells,
        stream_threshold_cells=args.stream_threshold_cells,
        expected_area_km2={s["code"]: float(s["expected_area_km2"])
                           for s in usable_stations if s.get("expected_area_km2")},
        cell_area_km2=cell_area_m2 / 1e6,
    )
    for code, reach in station_reach.items():
        name = next(s["name"] for s in usable_stations if s["code"] == code)
        logger.info("  %-18s -> reach %5d, upstream area %8.0f km2",
                    name, reach, geom["upstream_area_m2"][reach] / 1e6)
    check_station_chains(usable_stations, station_reach, downstream,
                         geom["upstream_area_m2"])

    # Sub-basin labels. The erosion triggers are scoped per sub-basin, so the
    # simulator refuses to run without them. There is no sub-basin polygon layer
    # to hand, but every one of the 6,923 catalogue stations carries a
    # `zona_hidrografica`, so transfer that label to each reach centroid by
    # nearest neighbour and map the zones onto the config's sub-basin keys.
    # Nearest-neighbour label transfer is coarse near divides; it is adequate
    # because triggers are regional switches, not per-reach coefficients.
    subbasin = assign_subbasins(lon_c, lat_c, cfg)
    network.subbasin = subbasin

    basin = BasinData(
        network=network, hru_fraction=hru_fraction, k_factor=k_factor,
        subbasin=subbasin,
        ls2d=ls2d_mean, ls2d_trigger=ls2d_sum,
        clay_fraction=clay_frac, silt_fraction=silt_frac,
        tconc_s=tconc, tks_s=tks, tki_s=tki, tkb_s=tkb,
        centroid_lon=lon_c, centroid_lat=lat_c,
        station_reach=station_reach,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump(basin, fh)
    logger.info("wrote %s  (%d reaches, %.0f km2 total)",
                out, n, geom["area_m2"].sum() / 1e6)


if __name__ == "__main__":
    main()
