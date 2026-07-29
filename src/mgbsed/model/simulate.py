"""Simulation driver: the daily loop that couples hydrology, hydrodynamics
and sediment.

Order of operations within one day, mirroring MGB-SED
(Buarque 2015; Foeger et al. 2022; Fig. "MGB-SED AS scheme"):

    forcing -> vertical water balance per HRU        (soil_water.step)
            -> three linear reservoirs -> lateral inflow
            -> local-inertial river/floodplain routing  (routing.advance)
            -> MUSLE sediment yield per HRU             (musle.musle_yield)
            -> catchment->channel delivery reservoirs   (sediment.deliver...)
            -> in-channel advection + floodplain deposition (sediment.step)

The hydrology is one-way coupled to the sediment: water drives sediment, never
the reverse. That is a real assumption of the model, and it is why the simulated
SSC peak can lag or lead the observed one without any feedback correcting it.

Outputs are accumulated into an xarray Dataset with dimensions
``(time, reach)``. Only the target period is written; warm-up days are stepped
but discarded.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import setup_logging
from . import musle as musle_mod
from . import sediment as sed_mod
from . import soil_water as sw
from .basin import BasinData
from .network import RiverNetwork
from .routing import LocalInertialRouter, RoutingState

logger = logging.getLogger("mgbsed.simulate")

SECONDS_PER_DAY = 86400.0


# ---------------------------------------------------------------------------
# forcing container
# ---------------------------------------------------------------------------


@dataclass
class Forcing:
    """Daily meteorological forcing already interpolated to unit catchments.

    All arrays are ``(n_time, n_cat)``. ``time`` is a DatetimeIndex covering the
    warm-up plus the target period.
    """

    time: pd.DatetimeIndex
    precip_mm: np.ndarray
    etp_mm: np.ndarray

    def __post_init__(self) -> None:
        n_t = len(self.time)
        for name in ("precip_mm", "etp_mm"):
            arr = getattr(self, name)
            if arr.shape[0] != n_t:
                raise ValueError(
                    f"Forcing.{name} has {arr.shape[0]} time steps but time has {n_t}"
                )
        if self.precip_mm.shape != self.etp_mm.shape:
            raise ValueError("precip and etp must share a shape")
        if np.any(~np.isfinite(self.precip_mm)):
            raise ValueError("precipitation contains non-finite values -- gap-fill first")
        if np.any(self.precip_mm < 0):
            raise ValueError("precipitation contains negative values")

    @property
    def n_cat(self) -> int:
        return int(self.precip_mm.shape[1])

    def subset(self, start: pd.Timestamp, end: pd.Timestamp) -> Forcing:
        mask = (self.time >= start) & (self.time <= end)
        return Forcing(
            time=self.time[mask],
            precip_mm=self.precip_mm[mask],
            etp_mm=self.etp_mm[mask],
        )


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    """Daily simulation output plus diagnostics."""

    time: pd.DatetimeIndex
    reach_ids: np.ndarray
    q_m3s: np.ndarray                     # (n_time, n_cat) daily mean discharge
    q_max_m3s: np.ndarray
    depth_m: np.ndarray
    flooded_area_km2: np.ndarray
    ssc_mg_l: np.ndarray                  # total suspended (clay + silt)
    qss_t_day: np.ndarray
    musle_yield_t_day: np.ndarray
    deposited_t_day: np.ndarray
    ssc_by_class: dict[str, np.ndarray] = field(default_factory=dict)
    qss_by_class: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)

    def series(self, reach_index: int, variable: str = "q_m3s") -> pd.Series:
        """One reach's time series as a pandas Series."""
        arr = getattr(self, variable)
        return pd.Series(arr[:, reach_index], index=self.time, name=variable)

    def at_station(self, basin: BasinData, code: str, variable: str = "q_m3s") -> pd.Series:
        return self.series(basin.reach_of(code), variable)

    def to_dataset(self):
        import xarray as xr

        data = {
            name: (("time", "reach"), getattr(self, name))
            for name in ("q_m3s", "q_max_m3s", "depth_m", "flooded_area_km2",
                         "ssc_mg_l", "qss_t_day", "musle_yield_t_day", "deposited_t_day")
        }
        for cname, arr in self.ssc_by_class.items():
            data[f"ssc_{cname}_mg_l"] = (("time", "reach"), arr)
        for cname, arr in self.qss_by_class.items():
            data[f"qss_{cname}_t_day"] = (("time", "reach"), arr)

        ds = xr.Dataset(data, coords={"time": self.time, "reach": self.reach_ids})
        ds.attrs.update({k: float(v) for k, v in self.diagnostics.items()})
        ds["q_m3s"].attrs["units"] = "m3 s-1"
        ds["ssc_mg_l"].attrs["units"] = "mg L-1"
        ds["qss_t_day"].attrs["units"] = "t day-1"
        ds["deposited_t_day"].attrs["units"] = "t day-1"
        ds["flooded_area_km2"].attrs["units"] = "km2"
        return ds

    def to_netcdf(self, path: str | Path, complevel: int = 4) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = self.to_dataset()
        encoding = {
            v: {"zlib": True, "complevel": complevel} for v in ds.data_vars
        }
        ds.to_netcdf(path, encoding=encoding)
        return path


@dataclass
class HydrologyCache:
    """Everything the sediment side needs from the water side, stored per day.

    The point is calibration cost. Steps 3-5 of the daily loop (MUSLE, delivery,
    in-channel transport) read the water state but never influence it: changing
    alpha, beta, alpha_tc, the C factor or the trigger thresholds cannot alter
    Dsup, discharge or depth. So the expensive part -- the vertical balance and
    the local-inertial routing, which sub-steps ~3,600 times a day to satisfy CFL
    and takes ~15 min for 1,096 days over 3,446 unit catchments -- can be run
    ONCE and replayed. Each MUSLE trial then costs seconds instead of minutes,
    which is the difference between a feasible calibration and a 10-hour one.

    Memory is ~260 MB for a 3-year run at this discretisation: ``dsup`` dominates
    because it is resolved per HRU (n_days x n_cat x n_hru), and it has to be,
    since MUSLE applies a different C factor to each HRU before summing.
    """

    time: pd.DatetimeIndex
    precip_mm: np.ndarray            # (n_days, n_cat) -- triggers need it
    dsup_hru: np.ndarray             # (n_days, n_cat, n_hru) mm
    split_sup: np.ndarray            # (n_days, n_cat) m3
    split_sub: np.ndarray
    split_gw: np.ndarray
    q_mean: np.ndarray               # (n_days, n_cat) m3/s
    q_max: np.ndarray
    depth_mean: np.ndarray           # m
    volume_m3: np.ndarray            # end-of-day channel volume
    volume_prev_m3: np.ndarray       # start-of-day channel volume
    flooded_area_m2: np.ndarray
    substeps_per_day: float
    water_residual_max_mm: float

    @property
    def n_days(self) -> int:
        return len(self.time)

    def nbytes(self) -> int:
        return sum(
            v.nbytes for v in vars(self).values() if isinstance(v, np.ndarray)
        )


# ---------------------------------------------------------------------------
# the simulator
# ---------------------------------------------------------------------------


class MGBSED:
    """A configured, reusable simulator.

    Construction is the expensive part (building the router, precomputing
    geometry); :meth:`run` can then be called many times with different
    parameters, which is what makes calibration affordable.
    """

    def __init__(
        self,
        cfg: Config,
        basin: BasinData,
        hru_params: sw.HRUParameters | None = None,
    ) -> None:
        self.cfg = cfg
        self.basin = basin
        self.net: RiverNetwork = basin.network

        self.hru_params = hru_params or sw.from_config(cfg.hru_params)
        if self.hru_params.n_hru != basin.n_hru:
            raise ValueError(
                f"HRU parameter file defines {self.hru_params.n_hru} HRUs but the basin "
                f"data has {basin.n_hru}"
            )

        self.musle_params = musle_mod.MusleParameters.from_config(cfg.get("musle", {}))
        self.triggers = musle_mod.TriggerSet.from_config(cfg.get("musle", {}))
        self.classes = sed_mod.SedimentClass.set_from_config(cfg.get("musle", {}))

        fp_cfg = cfg.get("hydrology.floodplain", {}) or {}
        self.router = LocalInertialRouter(
            self.net,
            theta=float(cfg.get("hydrology.theta_local_inertia", 0.7)),
            min_depth_m=float(cfg.get("hydrology.min_depth_m", 0.01)),
            cfl=float(cfg.get("hydrology.cfl", 0.5)),
        )
        self.sed_router = sed_mod.SedimentRouter(
            self.net,
            self.classes,
            water_temperature_c=float(fp_cfg.get("water_temperature_c", 20.0)),
            floodplain_deposition=bool(fp_cfg.get("deposition_enabled", True)),
        )

        self.dt_routing = float(cfg.period.dt_routing_s)
        self.dt_day = float(cfg.period.dt_hydrology_s)

    # -- main loop ---------------------------------------------------------

    def run(
        self,
        forcing: Forcing,
        collect_from: pd.Timestamp | None = None,
        progress: bool = True,
        check_mass_balance: bool = True,
    ) -> SimulationResult:
        """Run the coupled model over ``forcing``.

        Parameters
        ----------
        collect_from
            First day written to the output. Defaults to ``cfg.period.start``,
            so warm-up days are stepped but discarded.
        check_mass_balance
            Assert that the sediment budget closes. Cheap; leave it on.
        """
        setup_logging()
        basin, net = self.basin, self.net
        n_cat = basin.n_cat

        if forcing.n_cat != n_cat:
            raise ValueError(
                f"forcing has {forcing.n_cat} catchments but the basin has {n_cat}"
            )

        collect_from = collect_from or self.cfg.period.start
        keep_mask = forcing.time >= collect_from
        n_keep = int(keep_mask.sum())
        if n_keep == 0:
            raise ValueError(
                f"no forcing days on or after collect_from={collect_from.date()}"
            )

        # --- states --------------------------------------------------------
        soil_state = sw.SoilState.initialise(
            n_cat, self.hru_params,
            saturation=0.5,
            baseflow_mm=float(self.cfg.get("reservoirs.qb_init_mm", 0.5) or 0.5),
            area_m2=basin.area_m2,
        )
        route_state = RoutingState.initialise(net, initial_depth_fraction=0.1)
        sed_state = sed_mod.SedimentState.initialise(net.n, self.classes)

        # --- output buffers ------------------------------------------------
        def buf() -> np.ndarray:
            return np.zeros((n_keep, n_cat), dtype=np.float32)

        out = {
            name: buf()
            for name in ("q_m3s", "q_max_m3s", "depth_m", "flooded_area_km2",
                         "ssc_mg_l", "qss_t_day", "musle_yield_t_day", "deposited_t_day")
        }
        out_class_ssc = {c.name: buf() for c in self.classes}
        out_class_qss = {c.name: buf() for c in self.classes}

        hru_area = basin.hru_area_m2()
        substep_total = 0
        residual_max = 0.0
        k_write = 0

        iterator = range(len(forcing.time))
        # Only draw a progress bar on a terminal. Piped or captured output turns
        # a live bar into thousands of junk lines that bury the diagnostics.
        if progress and sys.stderr.isatty():
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="MGB-SED", unit="day")
            except ImportError:
                pass

        for t in iterator:
            precip = forcing.precip_mm[t][:, None]      # (n_cat, 1) -> broadcast over HRUs
            etp = forcing.etp_mm[t][:, None]

            # 1. vertical water balance + reservoirs -------------------------
            fluxes = sw.step(
                soil_state,
                precip=precip,
                etp=etp,
                params=self.hru_params,
                hru_fraction=basin.hru_fraction,
                area_m2=basin.area_m2,
                tks_s=basin.tks_s,
                tki_s=basin.tki_s,
                tkb_s=basin.tkb_s,
                dt_s=self.dt_day,
            )
            residual_max = max(residual_max, float(np.abs(fluxes.residual).max()))

            lateral = fluxes.q_surface + fluxes.q_subsurface + fluxes.q_groundwater

            # 2. hydrodynamic routing ---------------------------------------
            volume_prev = route_state.volume_m3.copy()
            routed = self.router.advance(
                route_state,
                lateral_inflow_m3s=lateral,
                dt_total_s=self.dt_day,
                dt_target_s=self.dt_routing,
            )
            substep_total += int(routed["n_substeps"][0])

            # 3. MUSLE erosion ----------------------------------------------
            # Triggers compare against the SUMMED LS2D aggregate (the scale the
            # paper's Table 1 thresholds are stated on); Eq. (1) multiplies by
            # the MEAN. See BasinData for why the two must not be interchanged.
            a_mult, b_mult = self.triggers.multipliers(
                precip_mm=forcing.precip_mm[t],
                ls2d=basin.ls2d_trigger,
                subbasin=basin.subbasin,
            )
            yield_hru = musle_mod.musle_yield(
                surface_runoff_mm=fluxes.dsup,
                area_m2=hru_area,
                tconc_s=basin.tconc_s[:, None],
                k_factor=basin.k_factor,
                c_factor=self.hru_params.c_musle[None, :],
                ls2d=basin.ls2d[:, None],
                params=self.musle_params,
                alpha_mult=a_mult[:, None],
                beta_mult=b_mult[:, None],
            )
            classes_hru = musle_mod.split_into_classes(
                yield_hru, basin.clay_fraction, basin.silt_fraction
            )
            yield_by_class = {k: v.sum(axis=1) for k, v in classes_hru.items()}

            # 4. delivery to the channel ------------------------------------
            split = self._runoff_split(fluxes, hru_area)
            released = sed_mod.deliver_to_channel(
                sed_state,
                yield_by_class=yield_by_class,
                runoff_split=split,
                tks_s=basin.tks_s,
                tki_s=basin.tki_s,
                tkb_s=basin.tkb_s,
                classes=self.classes,
                dt_s=self.dt_day,
            )

            # 5. in-channel transport + floodplain deposition ---------------
            flooded_m2 = net.flooded_area_m2(routed["depth_mean"])
            sed_out = self.sed_router.step(
                sed_state,
                released_t=released,
                discharge_m3s=routed["q_mean"],
                volume_m3=route_state.volume_m3,
                volume_prev_m3=volume_prev,
                flooded_area_m2=flooded_m2,
                dt_s=self.dt_day,
            )

            # 6. write output ------------------------------------------------
            if keep_mask[t]:
                out["q_m3s"][k_write] = routed["q_mean"]
                out["q_max_m3s"][k_write] = routed["q_max"]
                out["depth_m"][k_write] = routed["depth_mean"]
                out["flooded_area_km2"][k_write] = flooded_m2 * 1e-6
                out["musle_yield_t_day"][k_write] = yield_hru.sum(axis=1)

                ssc_total = np.zeros(n_cat)
                qss_total = np.zeros(n_cat)
                dep_total = np.zeros(n_cat)
                for cname, res in sed_out.items():
                    out_class_ssc[cname][k_write] = res["ssc_mg_l"]
                    qss_c = res["outflow_t"]          # tonnes over this day
                    out_class_qss[cname][k_write] = qss_c
                    ssc_total += res["ssc_mg_l"]
                    qss_total += qss_c
                    dep_total += res["deposited_t"]

                out["ssc_mg_l"][k_write] = ssc_total
                out["qss_t_day"][k_write] = qss_total
                out["deposited_t_day"][k_write] = dep_total
                k_write += 1

        # --- diagnostics ---------------------------------------------------
        mb_err = sed_mod.mass_balance_error(sed_state)
        diagnostics = {
            "sediment_mass_balance_error": mb_err,
            "water_balance_residual_max_mm": residual_max,
            "routing_substeps_total": float(substep_total),
            "routing_substeps_per_day": substep_total / max(len(forcing.time), 1),
            "sediment_input_t": sed_state.mass_budget.get("input", 0.0),
            "sediment_output_t": sed_state.mass_budget.get("output", 0.0),
            "sediment_deposited_t": sed_state.mass_budget.get("deposited", 0.0),
            "sediment_in_storage_t": sed_state.mass_budget.get("storage", 0.0),
        }

        logger.info(
            "run complete: %d days, sediment mass-balance error %.2e, "
            "max water residual %.2e mm, %.0f routing sub-steps/day",
            len(forcing.time), mb_err, residual_max,
            diagnostics["routing_substeps_per_day"],
        )

        if check_mass_balance and mb_err > 1e-6:
            raise AssertionError(
                f"sediment mass balance does not close (relative error {mb_err:.3e}). "
                "This is a bug in the exchange/advection bookkeeping, not a tolerance "
                "issue -- do not interpret the output."
            )
        if residual_max > 1e-6:
            logger.warning(
                "water balance residual reached %.2e mm -- check soil_water.step", residual_max
            )

        return SimulationResult(
            time=forcing.time[keep_mask],
            reach_ids=net.ids,
            q_m3s=out["q_m3s"],
            q_max_m3s=out["q_max_m3s"],
            depth_m=out["depth_m"],
            flooded_area_km2=out["flooded_area_km2"],
            ssc_mg_l=out["ssc_mg_l"],
            qss_t_day=out["qss_t_day"],
            musle_yield_t_day=out["musle_yield_t_day"],
            deposited_t_day=out["deposited_t_day"],
            ssc_by_class=out_class_ssc,
            qss_by_class=out_class_qss,
            diagnostics=diagnostics,
        )

    # -- split water / sediment for cheap calibration -----------------------

    def precompute_hydrology(self, forcing: Forcing) -> HydrologyCache:
        """Run only the water side and record what the sediment side consumes.

        Pair with :meth:`run_sediment`. Splitting the two is what makes MUSLE and
        trigger calibration affordable -- see :class:`HydrologyCache`.
        """
        setup_logging()
        basin, net = self.basin, self.net
        n_cat, n_days = basin.n_cat, len(forcing.time)
        if forcing.n_cat != n_cat:
            raise ValueError(
                f"forcing has {forcing.n_cat} catchments but the basin has {n_cat}"
            )

        soil_state = sw.SoilState.initialise(
            n_cat, self.hru_params,
            saturation=0.5,
            baseflow_mm=float(self.cfg.get("reservoirs.qb_init_mm", 0.5) or 0.5),
            area_m2=basin.area_m2,
        )
        route_state = RoutingState.initialise(net, initial_depth_fraction=0.1)
        hru_area = basin.hru_area_m2()
        n_hru = self.hru_params.n_hru

        def buf(*shape) -> np.ndarray:
            return np.zeros(shape, dtype=np.float32)

        cache = HydrologyCache(
            time=forcing.time,
            precip_mm=np.asarray(forcing.precip_mm, dtype=np.float32),
            dsup_hru=buf(n_days, n_cat, n_hru),
            split_sup=buf(n_days, n_cat), split_sub=buf(n_days, n_cat),
            split_gw=buf(n_days, n_cat),
            q_mean=buf(n_days, n_cat), q_max=buf(n_days, n_cat),
            depth_mean=buf(n_days, n_cat),
            volume_m3=buf(n_days, n_cat), volume_prev_m3=buf(n_days, n_cat),
            flooded_area_m2=buf(n_days, n_cat),
            substeps_per_day=0.0, water_residual_max_mm=0.0,
        )

        substep_total, residual_max = 0, 0.0
        for t in range(n_days):
            fluxes = sw.step(
                soil_state,
                precip=forcing.precip_mm[t][:, None],
                etp=forcing.etp_mm[t][:, None],
                params=self.hru_params,
                hru_fraction=basin.hru_fraction,
                area_m2=basin.area_m2,
                tks_s=basin.tks_s, tki_s=basin.tki_s, tkb_s=basin.tkb_s,
                dt_s=self.dt_day,
            )
            residual_max = max(residual_max, float(np.abs(fluxes.residual).max()))
            lateral = fluxes.q_surface + fluxes.q_subsurface + fluxes.q_groundwater

            volume_prev = route_state.volume_m3.copy()
            routed = self.router.advance(
                route_state, lateral_inflow_m3s=lateral,
                dt_total_s=self.dt_day, dt_target_s=self.dt_routing,
            )
            substep_total += int(routed["n_substeps"][0])

            sup, sub, gw = self._runoff_split(fluxes, hru_area)
            cache.dsup_hru[t] = fluxes.dsup
            cache.split_sup[t], cache.split_sub[t], cache.split_gw[t] = sup, sub, gw
            cache.q_mean[t] = routed["q_mean"]
            cache.q_max[t] = routed["q_max"]
            cache.depth_mean[t] = routed["depth_mean"]
            cache.volume_m3[t] = route_state.volume_m3
            cache.volume_prev_m3[t] = volume_prev
            cache.flooded_area_m2[t] = net.flooded_area_m2(routed["depth_mean"])

        cache.substeps_per_day = substep_total / max(n_days, 1)
        cache.water_residual_max_mm = residual_max
        logger.info(
            "hydrology cached: %d days, %.0f sub-steps/day, %.0f MB, residual %.2e mm",
            n_days, cache.substeps_per_day, cache.nbytes() / 1e6, residual_max,
        )
        return cache

    def run_sediment(
        self,
        cache: HydrologyCache,
        collect_from: pd.Timestamp | None = None,
        check_mass_balance: bool = True,
    ) -> SimulationResult:
        """Replay the sediment side over a cached hydrology.

        Equivalent to the sediment part of :meth:`run`, but reusing the water
        state, so it responds to alpha/beta/alpha_tc/C/triggers alone.
        """
        basin, net = self.basin, self.net
        n_cat = basin.n_cat
        collect_from = collect_from or self.cfg.period.start
        keep_mask = cache.time >= collect_from
        n_keep = int(keep_mask.sum())
        if n_keep == 0:
            raise ValueError(
                f"no cached days on or after collect_from={collect_from.date()}"
            )

        sed_state = sed_mod.SedimentState.initialise(net.n, self.classes)
        hru_area = basin.hru_area_m2()

        def buf() -> np.ndarray:
            return np.zeros((n_keep, n_cat), dtype=np.float32)

        out = {
            name: buf()
            for name in ("q_m3s", "q_max_m3s", "depth_m", "flooded_area_km2",
                         "ssc_mg_l", "qss_t_day", "musle_yield_t_day", "deposited_t_day")
        }
        out_class_ssc = {c.name: buf() for c in self.classes}
        out_class_qss = {c.name: buf() for c in self.classes}
        k_write = 0

        for t in range(cache.n_days):
            a_mult, b_mult = self.triggers.multipliers(
                precip_mm=cache.precip_mm[t],
                ls2d=basin.ls2d_trigger,
                subbasin=basin.subbasin,
            )
            yield_hru = musle_mod.musle_yield(
                surface_runoff_mm=cache.dsup_hru[t],
                area_m2=hru_area,
                tconc_s=basin.tconc_s[:, None],
                k_factor=basin.k_factor,
                c_factor=self.hru_params.c_musle[None, :],
                ls2d=basin.ls2d[:, None],
                params=self.musle_params,
                alpha_mult=a_mult[:, None],
                beta_mult=b_mult[:, None],
            )
            classes_hru = musle_mod.split_into_classes(
                yield_hru, basin.clay_fraction, basin.silt_fraction
            )
            yield_by_class = {k: v.sum(axis=1) for k, v in classes_hru.items()}

            released = sed_mod.deliver_to_channel(
                sed_state,
                yield_by_class=yield_by_class,
                runoff_split=(cache.split_sup[t], cache.split_sub[t], cache.split_gw[t]),
                tks_s=basin.tks_s, tki_s=basin.tki_s, tkb_s=basin.tkb_s,
                classes=self.classes, dt_s=self.dt_day,
            )
            sed_out = self.sed_router.step(
                sed_state,
                released_t=released,
                discharge_m3s=cache.q_mean[t],
                volume_m3=cache.volume_m3[t],
                volume_prev_m3=cache.volume_prev_m3[t],
                flooded_area_m2=cache.flooded_area_m2[t],
                dt_s=self.dt_day,
            )

            if keep_mask[t]:
                out["q_m3s"][k_write] = cache.q_mean[t]
                out["q_max_m3s"][k_write] = cache.q_max[t]
                out["depth_m"][k_write] = cache.depth_mean[t]
                out["flooded_area_km2"][k_write] = cache.flooded_area_m2[t] * 1e-6
                out["musle_yield_t_day"][k_write] = yield_hru.sum(axis=1)

                ssc_total = np.zeros(n_cat)
                qss_total = np.zeros(n_cat)
                dep_total = np.zeros(n_cat)
                for cname, res in sed_out.items():
                    out_class_ssc[cname][k_write] = res["ssc_mg_l"]
                    out_class_qss[cname][k_write] = res["outflow_t"]
                    ssc_total += res["ssc_mg_l"]
                    qss_total += res["outflow_t"]
                    dep_total += res["deposited_t"]
                out["ssc_mg_l"][k_write] = ssc_total
                out["qss_t_day"][k_write] = qss_total
                out["deposited_t_day"][k_write] = dep_total
                k_write += 1

        mb_err = sed_mod.mass_balance_error(sed_state)
        if check_mass_balance and abs(mb_err) > 1e-8:
            raise AssertionError(f"sediment mass balance error {mb_err:.3e}")

        return SimulationResult(
            time=cache.time[keep_mask],
            reach_ids=net.ids,
            q_m3s=out["q_m3s"], q_max_m3s=out["q_max_m3s"], depth_m=out["depth_m"],
            flooded_area_km2=out["flooded_area_km2"], ssc_mg_l=out["ssc_mg_l"],
            qss_t_day=out["qss_t_day"], musle_yield_t_day=out["musle_yield_t_day"],
            deposited_t_day=out["deposited_t_day"],
            ssc_by_class=out_class_ssc, qss_by_class=out_class_qss,
            diagnostics={
                "sediment_mass_balance_error": mb_err,
                "water_balance_residual_max_mm": cache.water_residual_max_mm,
                "routing_substeps_per_day": cache.substeps_per_day,
                "sediment_input_t": sed_state.mass_budget.get("input", 0.0),
                "sediment_output_t": sed_state.mass_budget.get("output", 0.0),
                "sediment_deposited_t": sed_state.mass_budget.get("deposited", 0.0),
            },
        )

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _runoff_split(
        fluxes: sw.WaterBalanceFluxes, hru_area_m2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fraction of the day's runoff on each pathway, per catchment.

        Sediment is apportioned to the three delivery reservoirs in the same
        proportion, so that a baseflow-dominated day releases its eroded mass
        slowly. Note the erosion itself is driven by ``dsup`` alone (MUSLE), so
        the split only controls *timing*, never the total.
        """
        sup = (fluxes.dsup * hru_area_m2).sum(axis=1)
        sub = (fluxes.dint * hru_area_m2).sum(axis=1)
        gw = (fluxes.dbas * hru_area_m2).sum(axis=1)
        return sup, sub, gw

    def with_parameters(
        self,
        hru_params: sw.HRUParameters | None = None,
        musle_params: musle_mod.MusleParameters | None = None,
        triggers: musle_mod.TriggerSet | None = None,
    ) -> MGBSED:
        """Shallow clone with substituted parameters -- the calibration hook.

        Reuses the (expensive) routers and geometry; only the parameter objects
        are swapped.
        """
        clone = object.__new__(MGBSED)
        clone.__dict__.update(self.__dict__)
        if hru_params is not None:
            if hru_params.n_hru != self.basin.n_hru:
                raise ValueError("replacement HRU parameters have the wrong length")
            clone.hru_params = hru_params
        if musle_params is not None:
            clone.musle_params = musle_params
        if triggers is not None:
            clone.triggers = triggers
        return clone


def run_from_config(
    cfg: Config,
    basin: BasinData,
    forcing: Forcing,
    progress: bool = True,
) -> SimulationResult:
    """Convenience entry point used by ``scripts/07_run_simulation.py``."""
    model = MGBSED(cfg, basin)
    return model.run(forcing, collect_from=cfg.period.start, progress=progress)
