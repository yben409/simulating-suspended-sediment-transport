"""Sediment delivery, in-channel advection and floodplain deposition.

Three stages, following Buarque (2015) and Foeger et al. (2022):

1. **Delivery.** The MUSLE yield of a unit catchment is released to the head of
   its river reach through three linear reservoirs, one per runoff pathway,
   with residence times multiplied by ``gamma`` (Fagundes et al. 2020). This is
   the sediment analogue of the water reservoirs and is what puts the sediment
   peak slightly after the runoff peak -- part of the hysteresis the paper
   analyses.

2. **In-channel transport.** Silt and clay are advected with the 1-D advection
   equation. Following the paper, suspended load is *neither deposited in nor
   eroded from the channel*: the channel is a pure conveyor. Each reach is
   treated as well mixed, which is the standard MGB-SED discretisation.

3. **Floodplain exchange.** Floodplains are taken as fully mixed with zero
   longitudinal velocity. Water entering carries sediment at the channel
   concentration; while it sits there, particles settle at their Stokes fall
   velocity. Sediment is retained when settling outpaces the return flux to the
   channel -- verbatim the mechanism described in the paper, and the reason the
   simulated QSS peak at the basin outlet is lower than upstream.

Mass balance is tracked explicitly (:attr:`SedimentState.mass_budget`) because a
sediment model that silently loses mass will still produce plausible-looking
concentration time series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..utils import scatter_add, stokes_fall_velocity
from .network import RiverNetwork

T_TO_KG = 1000.0
SECONDS_PER_DAY = 86400.0


@dataclass
class SedimentClass:
    """One routed particle size class."""

    name: str
    diameter_mm: float
    density_kg_m3: float = 2650.0
    gamma: float = 1.0            # travel-time multiplier for delivery

    def fall_velocity(self, water_temperature_c: float = 20.0) -> float:
        return float(
            stokes_fall_velocity(
                self.diameter_mm * 1.0e-3,
                particle_density=self.density_kg_m3,
                water_temperature_c=water_temperature_c,
            )
        )

    @classmethod
    def set_from_config(cls, musle_config: dict) -> list[SedimentClass]:
        classes_cfg = (musle_config or {}).get("classes", {})
        gammas = (musle_config or {}).get("gamma", {}) or {}
        out = []
        for name, spec in classes_cfg.items():
            out.append(
                cls(
                    name=name,
                    diameter_mm=float(spec["diameter_mm"]),
                    density_kg_m3=float(spec.get("density_kg_m3", 2650.0)),
                    gamma=float(gammas.get(name, 1.0)),
                )
            )
        if not out:
            raise ValueError("no sediment classes defined in musle.classes")
        # Finest first, so diagnostics list clay before silt consistently.
        out.sort(key=lambda c: c.diameter_mm)
        return out


@dataclass
class SedimentState:
    """Per-class sediment state. All masses in tonnes.

    ``delivery_*`` are the three catchment->channel linear reservoirs.
    ``channel`` is the suspended mass in transit in each reach.
    ``floodplain`` is suspended mass currently sitting on the floodplain.
    ``deposited`` is the cumulative mass that has settled out (the quantity the
    dredging discussion in the paper cares about).
    """

    delivery_surface: dict[str, np.ndarray]
    delivery_subsurface: dict[str, np.ndarray]
    delivery_groundwater: dict[str, np.ndarray]
    channel: dict[str, np.ndarray]
    floodplain: dict[str, np.ndarray]
    deposited: dict[str, np.ndarray]
    mass_budget: dict[str, float] = field(default_factory=dict)

    @classmethod
    def initialise(cls, n_reaches: int, classes: list[SedimentClass]) -> SedimentState:
        def zeros() -> dict[str, np.ndarray]:
            return {c.name: np.zeros(n_reaches, dtype=float) for c in classes}

        return cls(
            delivery_surface=zeros(),
            delivery_subsurface=zeros(),
            delivery_groundwater=zeros(),
            channel=zeros(),
            floodplain=zeros(),
            deposited=zeros(),
            mass_budget={"input": 0.0, "output": 0.0, "deposited": 0.0, "storage": 0.0},
        )

    def total_mass_t(self) -> float:
        """Everything currently held anywhere in the system."""
        total = 0.0
        for store in (self.delivery_surface, self.delivery_subsurface,
                      self.delivery_groundwater, self.channel, self.floodplain):
            total += float(sum(arr.sum() for arr in store.values()))
        return total

    def copy(self) -> SedimentState:
        def cp(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return {k: v.copy() for k, v in d.items()}

        return SedimentState(
            delivery_surface=cp(self.delivery_surface),
            delivery_subsurface=cp(self.delivery_subsurface),
            delivery_groundwater=cp(self.delivery_groundwater),
            channel=cp(self.channel),
            floodplain=cp(self.floodplain),
            deposited=cp(self.deposited),
            mass_budget=dict(self.mass_budget),
        )


# ---------------------------------------------------------------------------
# stage 1: delivery to the channel
# ---------------------------------------------------------------------------


def deliver_to_channel(
    state: SedimentState,
    yield_by_class: dict[str, np.ndarray],
    runoff_split: tuple[np.ndarray, np.ndarray, np.ndarray],
    tks_s: np.ndarray,
    tki_s: np.ndarray,
    tkb_s: np.ndarray,
    classes: list[SedimentClass],
    dt_s: float = SECONDS_PER_DAY,
) -> dict[str, np.ndarray]:
    """Route the daily MUSLE yield through the three delivery reservoirs.

    Parameters
    ----------
    yield_by_class
        ``{class_name: (n_cat,) tonnes/day}`` -- already summed over HRUs.
    runoff_split
        ``(f_sur, f_sub, f_gw)``, each ``(n_cat,)``, the fraction of the day's
        runoff volume taking each pathway. Eroded sediment is apportioned the
        same way, so a catchment whose runoff is mostly baseflow releases its
        sediment slowly. Fractions are renormalised if they do not sum to 1.
    tks_s, tki_s, tkb_s
        Water residence times; multiplied by each class's ``gamma``.

    Returns
    -------
    ``{class_name: (n_cat,) tonnes released to the channel this step}``
    """
    f_sur, f_sub, f_gw = (np.asarray(f, dtype=float) for f in runoff_split)
    total = f_sur + f_sub + f_gw
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.where(total > 0, 1.0 / total, 0.0)
    f_sur, f_sub, f_gw = f_sur * norm, f_sub * norm, f_gw * norm
    # A day with no runoff at all: send the yield down the surface path so the
    # mass is not silently dropped.
    dry = total <= 0
    f_sur = np.where(dry, 1.0, f_sur)

    released: dict[str, np.ndarray] = {}
    for c in classes:
        y = np.maximum(np.asarray(yield_by_class[c.name], dtype=float), 0.0)
        g = max(c.gamma, 1e-3)

        out = np.zeros_like(y)
        for store, frac, tk in (
            (state.delivery_surface, f_sur, tks_s),
            (state.delivery_subsurface, f_sub, tki_s),
            (state.delivery_groundwater, f_gw, tkb_s),
        ):
            v = store[c.name]
            inflow = y * frac
            t = np.maximum(np.asarray(tk, dtype=float) * g, dt_s * 1e-3)
            decay = np.exp(-dt_s / t)
            v_new = v * decay + (inflow / dt_s) * t * (1.0 - decay)
            out += v + inflow - v_new         # outflow from continuity
            store[c.name] = v_new

        released[c.name] = np.maximum(out, 0.0)

    state.mass_budget["input"] += float(
        sum(np.asarray(v, dtype=float).sum() for v in yield_by_class.values())
    )
    return released


# ---------------------------------------------------------------------------
# stage 2 + 3: in-channel advection with floodplain exchange
# ---------------------------------------------------------------------------


class SedimentRouter:
    """Advection of suspended classes along the reach graph.

    Numerics
    --------
    The scheme is explicit upwind on a well-mixed reach: a fraction
    ``q*dt/V_channel`` of each reach's suspended mass leaves per step and lands
    in the downstream reach on the *next* step. That one-step handover is what
    makes the update a pure scatter-add, with no Python loop over reaches --
    essential, because a 2-year run at dt=180 s over ~2,500 reaches is ~350,000
    steps per class.

    The alternative -- sweeping reaches in topological order so mass cascades
    through the whole network within a single step -- is available via
    ``cascade=True``. It costs a Python loop over reaches per step (orders of
    magnitude slower) and is only appropriate when the sediment step is a full
    day. It is kept for testing the fast path against a coarse-step reference,
    not for production runs.

    Note that the handover lag is not a real distortion at dt=180 s: the
    physical travel time is set by the residence time ``V/Q`` embedded in
    ``export_frac``, and the extra lag it introduces (one step per reach
    traversed) is far shorter than the days a pulse actually takes to cross the
    Magdalena.
    """

    def __init__(
        self,
        network: RiverNetwork,
        classes: list[SedimentClass],
        water_temperature_c: float = 20.0,
        floodplain_deposition: bool = True,
        min_volume_m3: float = 1.0,
        cascade: bool = False,
    ) -> None:
        self.net = network
        self.classes = classes
        self.deposition_on = bool(floodplain_deposition)
        self.min_volume = float(min_volume_m3)
        self.cascade = bool(cascade)
        self.fall_velocity = {
            c.name: c.fall_velocity(water_temperature_c) for c in classes
        }
        self.channel_capacity_m3 = network.channel_volume_m3()
        self._order = network.order
        self._downstream = network.downstream

        # Precomputed scatter indices for the fast path.
        self._has_dn = network.downstream >= 0
        self._src = np.flatnonzero(self._has_dn)
        self._dst = network.downstream[self._src].astype(np.int64)
        self._is_outlet = ~self._has_dn

    # -- helpers -----------------------------------------------------------

    def split_storage(self, volume_m3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split total reach storage into ``(channel, floodplain)`` volumes."""
        v = np.maximum(np.asarray(volume_m3, dtype=float), 0.0)
        v_ch = np.minimum(v, self.channel_capacity_m3)
        return v_ch, v - v_ch

    def _advect_scatter(
        self, mass: np.ndarray, export_frac: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised explicit upwind advection (the production path).

        Returns ``(outflow_t, new_mass_t)``. Exported mass lands downstream on
        the next step, so the whole update is one multiply plus one scatter-add.
        """
        outflow = mass * export_frac
        new_mass = mass - outflow
        # np.add.at, not fancy-index +=, so two tributaries at one confluence
        # both get counted.
        scatter_add(new_mass, self._dst, outflow[self._src])
        return outflow, new_mass

    def _advect_cascade(
        self, mass: np.ndarray, export_frac: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Topologically ordered sweep -- reference implementation only.

        Mass cascades through the entire network within a single step. Correct
        for a daily sediment step, but the Python loop over reaches makes it
        unusable at dt=180 s. See the class docstring.
        """
        outflow = np.zeros_like(mass)
        new_mass = mass.copy()
        for i in self._order:
            m_out = new_mass[i] * export_frac[i]
            outflow[i] = m_out
            new_mass[i] -= m_out
            d = int(self._downstream[i])
            if d >= 0:
                new_mass[d] += m_out
        return outflow, new_mass

    def concentration_mg_l(
        self, mass_t: np.ndarray, volume_m3: np.ndarray
    ) -> np.ndarray:
        """Convert tonnes in a volume to mg/L.

        1 t in 1 m3 = 1e9 mg / 1e3 L = 1e6 mg/L, hence the 1e6 factor.
        """
        v = np.maximum(np.asarray(volume_m3, dtype=float), self.min_volume)
        return np.maximum(np.asarray(mass_t, dtype=float), 0.0) / v * 1.0e6

    # -- one step ----------------------------------------------------------

    def step(
        self,
        state: SedimentState,
        released_t: dict[str, np.ndarray],
        discharge_m3s: np.ndarray,
        volume_m3: np.ndarray,
        volume_prev_m3: np.ndarray,
        flooded_area_m2: np.ndarray,
        dt_s: float,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Advance sediment transport by one step.

        Parameters
        ----------
        released_t
            Mass entering each reach from its own catchment this step [t].
        discharge_m3s
            Discharge leaving each reach (from the hydrodynamic solver).
        volume_m3, volume_prev_m3
            Reach storage at the end and start of the step; their difference
            drives the channel<->floodplain water exchange.
        flooded_area_m2
            Inundated area per reach, the settling area for deposition.

        Returns
        -------
        ``{class_name: {"qss_t_s": ..., "ssc_mg_l": ..., "deposited_t": ...}}``
        """
        net = self.net
        q = np.maximum(np.asarray(discharge_m3s, dtype=float), 0.0)

        v_ch, v_fp = self.split_storage(volume_m3)
        v_ch_prev, v_fp_prev = self.split_storage(volume_prev_m3)
        d_fp = v_fp - v_fp_prev            # >0 flooding, <0 draining

        results: dict[str, dict[str, np.ndarray]] = {}

        for c in self.classes:
            mass_ch = state.channel[c.name]
            mass_fp = state.floodplain[c.name]

            # --- add local delivery -----------------------------------------
            mass_ch = mass_ch + np.maximum(released_t[c.name], 0.0)

            # --- channel <-> floodplain water exchange ----------------------
            # Sediment moves with the water at the *donor* concentration.
            conc_ch = np.where(v_ch > self.min_volume, mass_ch / np.maximum(v_ch, self.min_volume), 0.0)
            conc_fp = np.where(v_fp_prev > self.min_volume,
                               mass_fp / np.maximum(v_fp_prev, self.min_volume), 0.0)

            to_fp = np.where(d_fp > 0, np.minimum(conc_ch * d_fp, mass_ch), 0.0)
            to_ch = np.where(d_fp < 0, np.minimum(conc_fp * (-d_fp), mass_fp), 0.0)

            mass_ch = mass_ch - to_fp + to_ch
            mass_fp = mass_fp + to_fp - to_ch

            # --- floodplain settling ----------------------------------------
            deposited_now = np.zeros_like(mass_fp)
            if self.deposition_on:
                ws = self.fall_velocity[c.name]                 # m/s
                v_fp_now = np.maximum(v_fp, self.min_volume)
                conc_fp_now = np.where(v_fp > self.min_volume, mass_fp / v_fp_now, 0.0)
                # Mass settling through the bed area over the step.
                settle = conc_fp_now * ws * np.maximum(flooded_area_m2, 0.0) * dt_s
                deposited_now = np.minimum(settle, mass_fp)
                mass_fp = mass_fp - deposited_now
                state.deposited[c.name] = state.deposited[c.name] + deposited_now

            # --- in-channel advection, upstream to downstream ---------------
            # Fraction of the reach's channel water leaving this step. Capped at
            # 1 so a reach can never export more than it holds (this is the
            # numerical stability condition of the explicit upwind scheme).
            with np.errstate(divide="ignore", invalid="ignore"):
                export_frac = np.where(
                    v_ch > self.min_volume,
                    np.clip(q * dt_s / np.maximum(v_ch, self.min_volume), 0.0, 1.0),
                    np.where(q > 0, 1.0, 0.0),
                )

            if self.cascade:
                outflow, new_mass = self._advect_cascade(mass_ch, export_frac)
            else:
                outflow, new_mass = self._advect_scatter(mass_ch, export_frac)

            state.channel[c.name] = np.maximum(new_mass, 0.0)
            state.floodplain[c.name] = np.maximum(mass_fp, 0.0)

            # --- outputs -----------------------------------------------------
            qss_t_s = outflow / dt_s
            ssc = self.concentration_mg_l(new_mass, v_ch)

            results[c.name] = {
                "qss_t_s": qss_t_s,
                "ssc_mg_l": ssc,
                "deposited_t": deposited_now,
                "outflow_t": outflow,
            }

            # mass leaving the domain
            state.mass_budget["output"] += float(outflow[net.outlets].sum())
            state.mass_budget["deposited"] += float(deposited_now.sum())

        state.mass_budget["storage"] = state.total_mass_t()
        return results


def total_suspended(
    per_class: dict[str, dict[str, np.ndarray]],
    key: str,
) -> np.ndarray:
    """Sum a per-class output across classes (clay + silt = total suspended)."""
    arrays = [v[key] for v in per_class.values()]
    if not arrays:
        raise ValueError("no sediment classes in results")
    return np.sum(arrays, axis=0)


def mass_balance_error(state: SedimentState) -> float:
    """Relative mass-balance closure error [-].

    ``input = output + deposited + storage`` must hold. Anything above ~1e-6 is
    a bug in the exchange or advection bookkeeping, not a rounding artefact --
    the simulation driver asserts on it.
    """
    b = state.mass_budget
    inp = b.get("input", 0.0)
    if inp <= 0:
        return 0.0
    closure = inp - (b.get("output", 0.0) + b.get("deposited", 0.0) + b.get("storage", 0.0))
    return float(abs(closure) / inp)
