"""Build the daily forcing arrays the simulator consumes.

Two jobs:

1. **Interpolate gauge precipitation to unit catchments** with inverse distance
   weighting, exactly as the paper did (176 gauges for the historical period,
   115 for the event simulation). IDW is crude but it is what MGB uses, and in a
   basin as gauge-sparse as the Magdalena the interpolation choice matters less
   than the gauge network itself -- which is why :func:`gauge_coverage_report`
   exists.

2. **Compute per-catchment potential evapotranspiration** from gridded climate
   (ERA5), per HRU, using Penman-Monteith.

Everything returns arrays shaped ``(n_time, n_cat)`` ready for
:class:`mgbsed.model.simulate.Forcing`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..model import evapotranspiration as et
from ..model.soil_water import HRUParameters

logger = logging.getLogger("mgbsed.forcing")

EARTH_RADIUS_KM = 6371.0


# ---------------------------------------------------------------------------
# distances
# ---------------------------------------------------------------------------


def haversine_km(
    lon1: np.ndarray, lat1: np.ndarray, lon2: np.ndarray, lat2: np.ndarray
) -> np.ndarray:
    """Great-circle distance [km]; broadcasts, so pass ``(n,1)`` and ``(1,m)``
    to get an ``(n,m)`` matrix."""
    lon1, lat1, lon2, lat2 = (np.deg2rad(np.asarray(a, dtype=float))
                              for a in (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# IDW interpolation
# ---------------------------------------------------------------------------


def idw_weights(
    target_lon: np.ndarray,
    target_lat: np.ndarray,
    source_lon: np.ndarray,
    source_lat: np.ndarray,
    power: float = 2.0,
    max_stations: int = 8,
    max_distance_km: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute IDW weights from gauges to unit-catchment centroids.

    Returns ``(neighbour_index, weights)``, both ``(n_target, max_stations)``.
    Weights are renormalised per row over the neighbours actually inside
    ``max_distance_km``; a target with no gauge in range gets all-zero weights,
    which :func:`interpolate_precipitation` then flags rather than silently
    filling with zero rain.

    Computing the weights once and reusing them for every day is what makes
    interpolating 25 years of daily rainfall over thousands of catchments cheap.
    """
    d = haversine_km(
        np.asarray(target_lon)[:, None], np.asarray(target_lat)[:, None],
        np.asarray(source_lon)[None, :], np.asarray(source_lat)[None, :],
    )
    n_src = d.shape[1]
    k = int(min(max_stations, n_src))

    nearest = np.argsort(d, axis=1)[:, :k]
    rows = np.arange(d.shape[0])[:, None]
    dist = d[rows, nearest]

    in_range = dist <= max_distance_km
    # A gauge sitting exactly on the centroid would divide by zero; 10 m floor.
    w = np.where(in_range, 1.0 / np.power(np.maximum(dist, 0.01), power), 0.0)

    total = w.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(total > 0, w / total, 0.0)

    orphans = int((total.ravel() == 0).sum())
    if orphans:
        logger.warning(
            "%d of %d unit catchments have no rain gauge within %.0f km",
            orphans, d.shape[0], max_distance_km,
        )
    return nearest, w


def interpolate_precipitation(
    gauge_data: pd.DataFrame,
    neighbour_index: np.ndarray,
    weights: np.ndarray,
    fallback: pd.DataFrame | None = None,
) -> np.ndarray:
    """Apply IDW weights to a daily gauge table.

    Parameters
    ----------
    gauge_data
        ``(n_time, n_gauges)`` DataFrame of daily precipitation [mm], columns in
        the same order as the coordinates passed to :func:`idw_weights`. NaNs
        (missing days) are handled by renormalising over the gauges that *did*
        report that day -- not by treating them as zero rain, which would
        fabricate droughts.
    fallback
        Optional ``(n_time, n_cat)`` gridded product (CHIRPS/ERA5) used where no
        gauge reported at all. Strongly recommended for the Magdalena.

    Returns
    -------
    ``(n_time, n_cat)`` array.
    """
    values = gauge_data.to_numpy(dtype=float)                 # (n_t, n_g)
    n_t = values.shape[0]
    n_cat = neighbour_index.shape[0]

    if values.shape[1] < neighbour_index.max() + 1:
        raise ValueError(
            f"gauge_data has {values.shape[1]} columns but the weights reference "
            f"index {int(neighbour_index.max())}"
        )

    # (n_t, n_cat, k) gathered gauge values
    gathered = values[:, neighbour_index]
    w = np.broadcast_to(weights, gathered.shape)

    valid = np.isfinite(gathered)
    w_eff = np.where(valid, w, 0.0)
    total = w_eff.sum(axis=2)

    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            total > 0,
            np.nansum(np.where(valid, gathered, 0.0) * w_eff, axis=2) / np.maximum(total, 1e-12),
            np.nan,
        )

    n_missing = int(np.isnan(out).sum())
    if n_missing:
        pct = 100.0 * n_missing / (n_t * n_cat)
        if fallback is not None:
            fb = np.asarray(fallback, dtype=float)
            if fb.shape != out.shape:
                raise ValueError(f"fallback shape {fb.shape} != {out.shape}")
            out = np.where(np.isnan(out), fb, out)
            logger.info("filled %.2f%% of catchment-days from the fallback product", pct)
        else:
            raise ValueError(
                f"{n_missing} catchment-days ({pct:.2f}%) have no gauge data and no "
                "fallback product was supplied. Set data.precipitation.fallback in the "
                "config and pass the gridded array -- filling with zero rain would "
                "invent droughts and suppress erosion."
            )

    return np.maximum(out, 0.0)


def gauge_coverage_report(
    target_lon: np.ndarray,
    target_lat: np.ndarray,
    source_lon: np.ndarray,
    source_lat: np.ndarray,
    gauge_data: pd.DataFrame,
) -> pd.DataFrame:
    """Diagnose the rain-gauge network before trusting any simulation.

    Reports, per catchment, the distance to the nearest gauge and how much of
    the period that gauge actually reported. In the Magdalena, gauge density in
    the eastern plains and the upper Cauca is far lower than in the Guaiba, so
    this table should be in the presentation: it is the honest bound on what the
    model can resolve.
    """
    d = haversine_km(
        np.asarray(target_lon)[:, None], np.asarray(target_lat)[:, None],
        np.asarray(source_lon)[None, :], np.asarray(source_lat)[None, :],
    )
    nearest = np.argmin(d, axis=1)
    completeness = gauge_data.notna().mean(axis=0).to_numpy(dtype=float)

    return pd.DataFrame({
        "nearest_gauge_col": nearest,
        "distance_km": d[np.arange(d.shape[0]), nearest],
        "n_gauges_within_50km": (d <= 50).sum(axis=1),
        "n_gauges_within_100km": (d <= 100).sum(axis=1),
        "nearest_gauge_completeness": completeness[nearest],
    })


# ---------------------------------------------------------------------------
# potential evapotranspiration
# ---------------------------------------------------------------------------


def compute_etp(
    climate: pd.DataFrame,
    hru_params: HRUParameters,
    latitude: np.ndarray,
    area_weighted: bool = True,
    hru_fraction: np.ndarray | None = None,
) -> np.ndarray:
    """Per-catchment daily ETp [mm/day] from gridded climate.

    ``climate`` must be a MultiIndex-free DataFrame indexed by date with columns
    ``t_air_c``, ``vapour_pressure_kpa``, ``pressure_kpa``, ``wind_ms``,
    ``solar_mj_m2_day``, each holding ``(n_cat,)``-wide values -- i.e. a wide
    frame with one column block per variable is *not* what this takes. Use
    :func:`compute_etp_gridded` for the array form; this wrapper is for the
    single-series-per-catchment case built by ``scripts/02_build_forcing.py``.

    Because ETp depends on albedo, LAI, roughness and canopy resistance, it is
    computed per HRU and then either returned area-weighted to one value per
    catchment (``area_weighted=True``, what the simulator uses via broadcasting)
    or left per HRU.
    """
    required = ["t_air_c", "vapour_pressure_kpa", "pressure_kpa", "wind_ms",
                "solar_mj_m2_day"]
    missing = [c for c in required if c not in climate.columns]
    if missing:
        raise ValueError(f"climate frame is missing columns: {missing}")

    n_t = len(climate)
    n_hru = hru_params.n_hru

    etp_hru = np.empty((n_t, n_hru), dtype=float)
    for j in range(n_hru):
        etp_hru[:, j] = et.penman_monteith(
            t_air=climate["t_air_c"].to_numpy(dtype=float),
            vapour_pressure=climate["vapour_pressure_kpa"].to_numpy(dtype=float),
            pressure_kpa=climate["pressure_kpa"].to_numpy(dtype=float),
            wind_speed=climate["wind_ms"].to_numpy(dtype=float),
            solar_radiation=climate["solar_mj_m2_day"].to_numpy(dtype=float),
            albedo=hru_params.albedo[j],
            z0=hru_params.z0[j],
            surface_resistance=hru_params.rs[j],
        )

    if not area_weighted:
        return etp_hru
    if hru_fraction is None:
        raise ValueError("area_weighted=True requires hru_fraction")

    # (n_t, n_hru) x (n_cat, n_hru) -> (n_t, n_cat)
    return etp_hru @ np.asarray(hru_fraction, dtype=float).T


def compute_etp_gridded(
    t_air_c: np.ndarray,
    vapour_pressure_kpa: np.ndarray,
    pressure_kpa: np.ndarray,
    wind_ms: np.ndarray,
    solar_mj_m2_day: np.ndarray,
    hru_params: HRUParameters,
    hru_fraction: np.ndarray,
) -> np.ndarray:
    """Area-weighted ETp [mm/day], shape ``(n_time, n_cat)``.

    All climate arrays are ``(n_time, n_cat)`` -- already interpolated to unit
    catchments. This is the production path.
    """
    arrays = (t_air_c, vapour_pressure_kpa, pressure_kpa, wind_ms, solar_mj_m2_day)
    shapes = {np.shape(a) for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"climate arrays have inconsistent shapes: {shapes}")

    n_t, n_cat = np.shape(t_air_c)
    frac = np.asarray(hru_fraction, dtype=float)
    if frac.shape[0] != n_cat:
        raise ValueError(f"hru_fraction has {frac.shape[0]} catchments, climate has {n_cat}")

    out = np.zeros((n_t, n_cat), dtype=float)
    for j in range(hru_params.n_hru):
        etp_j = et.penman_monteith(
            t_air=t_air_c,
            vapour_pressure=vapour_pressure_kpa,
            pressure_kpa=pressure_kpa,
            wind_speed=wind_ms,
            solar_radiation=solar_mj_m2_day,
            albedo=hru_params.albedo[j],
            z0=hru_params.z0[j],
            surface_resistance=hru_params.rs[j],
        )
        out += etp_j * frac[None, :, j]
    return out


def relative_humidity_to_vapour_pressure(
    t_air_c: np.ndarray, rh_pct: np.ndarray
) -> np.ndarray:
    """Convenience wrapper: IDEAM reports RH, ERA5 reports dewpoint."""
    return et.vapour_pressure_from_rh(t_air_c, rh_pct)


def dewpoint_to_vapour_pressure(t_dew_c: np.ndarray) -> np.ndarray:
    return et.vapour_pressure_from_dewpoint(t_dew_c)
