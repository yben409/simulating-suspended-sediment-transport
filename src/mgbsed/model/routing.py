"""Local-inertial hydrodynamic routing (Bates et al. 2010).

MGB-IPH routes streamflow with the local-inertial (or "inertial wave")
simplification of the 1-D Saint-Venant equations: the advective acceleration
term is dropped but local acceleration is kept, so backwater and floodplain
storage effects survive while the solution stays explicit. Momentum, per unit
width:

    q^{n+1} = ( q^n + g * dt * h_flow * S )
              / ( 1 + g * dt * n^2 * |q^n| / h_flow^{7/3} )

with ``S = d(z + h)/dx`` the *water-surface* slope (not the bed slope) and
``h_flow`` the depth over the higher of the two bed elevations. Continuity is
then a simple volume update per reach.

This is what lets the model reproduce the flood-peak attenuation the paper
attributes to the Jacui floodplains -- and the Magdalena's momposina depression
is an even stronger case of the same behaviour, so the floodplain coupling is
not optional here.

Stability
---------
Explicit, so it needs ``dt <= cfl * dx / sqrt(g*h)``. With ~100 km2 unit
catchments (dx of order 20 km) and depths up to 15 m the limit is a few hundred
seconds; the config default of 180 s has margin. :func:`adaptive_dt` checks it
every day and sub-steps when needed rather than going unstable silently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils import batch_interp, scatter_add
from .network import GRAVITY, RiverNetwork


@dataclass
class RoutingState:
    """Hydrodynamic state.

    Attributes
    ----------
    volume_m3
        Water stored in each reach (channel + floodplain), ``(n,)``.
    discharge_m3s
        Discharge on the link leaving each reach, ``(n,)``. Retained between
        steps because the local-inertial scheme is *momentum* based: ``q^n``
        appears on the right-hand side.
    depth_m
        Cached depth, kept in sync with ``volume_m3``.
    """

    volume_m3: np.ndarray
    discharge_m3s: np.ndarray
    depth_m: np.ndarray

    @classmethod
    def initialise(
        cls,
        network: RiverNetwork,
        initial_depth_fraction: float = 0.1,
        initial_discharge_m3s: np.ndarray | float = 0.0,
    ) -> RoutingState:
        depth = network.depth_m * float(initial_depth_fraction)
        volume = network.depth_to_volume(depth)
        q = np.broadcast_to(
            np.asarray(initial_discharge_m3s, dtype=float), (network.n,)
        ).astype(float).copy()
        return cls(volume_m3=volume, discharge_m3s=q, depth_m=depth)

    def copy(self) -> RoutingState:
        return RoutingState(
            volume_m3=self.volume_m3.copy(),
            discharge_m3s=self.discharge_m3s.copy(),
            depth_m=self.depth_m.copy(),
        )


class LocalInertialRouter:
    """Local-inertial solver bound to one :class:`RiverNetwork`.

    Precomputes everything that does not change between steps (link masks,
    interface bed elevations, curve tables) so the inner loop is a handful of
    vectorised array operations.
    """

    def __init__(
        self,
        network: RiverNetwork,
        theta: float = 0.7,
        min_depth_m: float = 0.01,
        cfl: float = 0.5,
        froude_limit: float = 1.0,
    ) -> None:
        self.net = network
        self.theta = float(np.clip(theta, 0.0, 1.0))
        self.min_depth = float(min_depth_m)
        self.cfl = float(cfl)
        self.froude_limit = float(froude_limit)

        n = network.n
        self.has_downstream = network.downstream >= 0
        self.link_up = np.flatnonzero(self.has_downstream)
        self.link_dn = network.downstream[self.link_up].astype(np.int64)

        # Distance between reach centroids: half of each reach length.
        self.link_dx = 0.5 * (network.length_m[self.link_up] + network.length_m[self.link_dn])
        self.link_dx = np.maximum(self.link_dx, 1.0)

        # Interface geometry
        self.link_bed = np.maximum(
            network.bed_elevation_m[self.link_up], network.bed_elevation_m[self.link_dn]
        )
        self.link_width = 0.5 * (network.width_m[self.link_up] + network.width_m[self.link_dn])
        self.link_manning = 0.5 * (network.manning[self.link_up] + network.manning[self.link_dn])

        # Outlet reaches drain with a kinematic (normal-depth) boundary.
        self.outlet_idx = network.outlets
        self._n_reaches = n

        self._has_fp = network.has_floodplain
        if self._has_fp:
            # Level-volume tables, so the inversion is a single batch
            # interpolation per step rather than a loop over reaches.
            self._fp_level = np.asarray(network.fp_level_m, dtype=float)
            self._fp_volume = np.asarray(network.fp_volume_m3, dtype=float)

        # Dead storage below the dry-cell threshold. Constant, so precompute it
        # instead of rebuilding it inside every sub-step.
        self._dead_volume = self.volume_from_depth(
            np.full(n, self.min_depth, dtype=float)
        )

    # -- geometry ----------------------------------------------------------

    def depth_from_volume(self, volume_m3: np.ndarray) -> np.ndarray:
        v = np.maximum(volume_m3, 0.0)
        if self._has_fp:
            return np.maximum(batch_interp(v, self._fp_volume, self._fp_level), 0.0)
        return v / np.maximum(self.net.width_m * self.net.length_m, 1e-6)

    def volume_from_depth(self, depth_m: np.ndarray) -> np.ndarray:
        h = np.maximum(depth_m, 0.0)
        if self._has_fp:
            return np.maximum(batch_interp(h, self._fp_level, self._fp_volume), 0.0)
        return h * self.net.width_m * self.net.length_m

    # -- stability ---------------------------------------------------------

    def adaptive_dt(self, depth_m: np.ndarray, dt_target: float) -> tuple[float, int]:
        """Return ``(dt_used, n_substeps)`` satisfying the Courant condition.

        Rather than error out on a deep flood peak, the step is halved as many
        times as needed. ``n_substeps`` is reported so a run can log how much
        extra work the peaks cost.
        """
        h = np.maximum(depth_m, self.min_depth)
        dt_max = float(np.min(self.cfl * self.net.length_m / np.sqrt(GRAVITY * h)))
        if dt_max >= dt_target:
            return dt_target, 1
        n_sub = int(np.ceil(dt_target / max(dt_max, 1e-3)))
        n_sub = min(n_sub, 4096)  # hard cap; beyond this the setup is wrong
        return dt_target / n_sub, n_sub

    # -- one step ----------------------------------------------------------

    def step(
        self,
        state: RoutingState,
        lateral_inflow_m3s: np.ndarray,
        dt_s: float,
    ) -> np.ndarray:
        """Advance one hydrodynamic step. Returns discharge leaving each reach.

        ``lateral_inflow_m3s`` is the sum of the three linear-reservoir outflows
        for each unit catchment, held constant over the step.
        """
        net = self.net
        wse = net.bed_elevation_m + np.maximum(state.depth_m, 0.0)

        up, dn = self.link_up, self.link_dn

        # --- momentum on each link ----------------------------------------
        wse_up, wse_dn = wse[up], wse[dn]
        h_flow = np.maximum(np.maximum(wse_up, wse_dn) - self.link_bed, 0.0)

        slope = (wse_up - wse_dn) / self.link_dx

        q_prev = state.discharge_m3s[up]
        # Per-unit-width flux; the friction term is written in terms of q/w.
        wet = h_flow > self.min_depth
        q_unit_prev = np.where(wet, q_prev / np.maximum(self.link_width, 1e-6), 0.0)

        numerator = q_unit_prev + GRAVITY * dt_s * h_flow * slope
        friction = (
            GRAVITY * dt_s * self.link_manning**2 * np.abs(q_unit_prev)
            / np.power(np.maximum(h_flow, self.min_depth), 7.0 / 3.0)
        )
        # theta blends the previous flux into the friction denominator
        # (Almeida et al. 2012): theta=1 recovers pure Bates, lower values damp
        # the oscillation that appears on very flat reaches -- and the lower
        # Magdalena is very flat.
        q_unit = numerator / (1.0 + self.theta * friction)
        q_new = np.where(wet, q_unit * self.link_width, 0.0)

        # --- limiters ------------------------------------------------------
        # 1. Froude cap: the local-inertial form has no advective term, so it
        #    cannot represent genuinely supercritical flow. Capping keeps steep
        #    Andean headwater reaches from blowing up.
        c = np.sqrt(GRAVITY * np.maximum(h_flow, self.min_depth))
        q_cap = self.froude_limit * c * h_flow * self.link_width
        q_new = np.clip(q_new, -q_cap, q_cap)

        # 2. Volume limiter: a link may not drain more than the donor holds
        #    over the step (dead storage below min_depth is not available).
        v_avail = np.maximum(state.volume_m3 - self._dead_volume, 0.0)
        q_new = np.minimum(q_new, v_avail[up] / dt_s)         # forward flow
        q_new = np.maximum(q_new, -v_avail[dn] / dt_s)        # reverse flow

        # --- outlet boundary: normal depth (kinematic) ---------------------
        q_out = np.zeros(self._n_reaches, dtype=float)
        q_out[up] = q_new
        if self.outlet_idx.size:
            oi = self.outlet_idx
            h_full = np.maximum(state.depth_m, 0.0)
            h_o = h_full[oi]
            # The geometry helpers are bound to the full per-reach parameter
            # vectors, so they must be evaluated on the full depth array and
            # then sliced -- passing a subset would misalign width/length.
            a = net.cross_section_area(h_full)[oi]
            p = np.maximum(net.wetted_perimeter(h_full)[oi], 1e-6)
            r = a / p
            q_manning = (
                a * np.power(np.maximum(r, 1e-6), 2.0 / 3.0)
                * np.sqrt(net.slope[oi]) / np.maximum(net.manning[oi], 1e-4)
            )
            q_manning = np.where(h_o > self.min_depth, q_manning, 0.0)
            q_out[oi] = np.minimum(q_manning, v_avail[oi] / dt_s)

        # --- continuity ----------------------------------------------------
        inflow = np.asarray(lateral_inflow_m3s, dtype=float).copy()
        scatter_add(inflow, dn, q_new)                        # tributary inflow

        state.volume_m3 = np.maximum(state.volume_m3 + dt_s * (inflow - q_out), 0.0)
        state.depth_m = self.depth_from_volume(state.volume_m3)
        state.discharge_m3s = q_out

        return q_out

    # -- a whole day -------------------------------------------------------

    def advance(
        self,
        state: RoutingState,
        lateral_inflow_m3s: np.ndarray,
        dt_total_s: float,
        dt_target_s: float,
    ) -> dict[str, np.ndarray]:
        """Route one hydrological step (typically one day) in inner sub-steps.

        Returns period means/maxima that the sediment module and the output
        writer consume:

        ``q_mean``, ``q_max``, ``depth_mean``, ``depth_max``,
        ``volume_end``, ``n_substeps``.
        """
        elapsed = 0.0
        q_sum = np.zeros(self._n_reaches, dtype=float)
        h_sum = np.zeros(self._n_reaches, dtype=float)
        q_max = np.zeros(self._n_reaches, dtype=float)
        h_max = np.zeros(self._n_reaches, dtype=float)
        n_steps = 0
        total_substeps = 0

        while elapsed < dt_total_s - 1e-9:
            dt_used, _ = self.adaptive_dt(state.depth_m, dt_target_s)
            # Count the step actually TAKEN. The earlier code added n_sub -- the
            # number of steps adaptive_dt says would be needed -- on every
            # iteration of this loop, so the reported count grew roughly
            # quadratically and a run doing ~2,800 real steps/day reported
            # 14,437. That sent us hunting a phantom performance problem.
            total_substeps += 1
            dt = min(dt_used, dt_total_s - elapsed)

            q = self.step(state, lateral_inflow_m3s, dt)

            q_sum += q * dt
            h_sum += state.depth_m * dt
            q_max = np.maximum(q_max, q)
            h_max = np.maximum(h_max, state.depth_m)
            elapsed += dt
            n_steps += 1

            if n_steps > 100_000:
                raise RuntimeError(
                    "routing did not complete the step in 100k sub-steps -- "
                    "check reach lengths, slopes and the CFL setting"
                )

        return {
            "q_mean": q_sum / dt_total_s,
            "q_max": q_max,
            "depth_mean": h_sum / dt_total_s,
            "depth_max": h_max,
            "volume_end": state.volume_m3.copy(),
            "n_substeps": np.asarray([total_substeps], dtype=np.int64),
        }


def muskingum_cunge_step(
    inflow: np.ndarray,
    outflow_prev: np.ndarray,
    inflow_prev: np.ndarray,
    celerity_ms: np.ndarray,
    length_m: np.ndarray,
    dt_s: float,
    x: float = 0.3,
) -> np.ndarray:
    """Muskingum-Cunge reach routing -- a cheap fallback.

    Provided for two reasons: it gives a fast first-pass hydrology calibration
    (minutes instead of hours) before the hydrodynamic runs, and it is a useful
    sanity check that a strange local-inertial result is a floodplain effect and
    not a solver artefact. It cannot represent backwater or floodplain storage,
    so it must not be used for the final sediment numbers.
    """
    k = np.maximum(length_m / np.maximum(celerity_ms, 1e-3), dt_s * 0.5)
    denom = 2.0 * k * (1.0 - x) + dt_s
    c0 = (dt_s - 2.0 * k * x) / denom
    c1 = (dt_s + 2.0 * k * x) / denom
    c2 = (2.0 * k * (1.0 - x) - dt_s) / denom
    return np.maximum(c0 * inflow + c1 * inflow_prev + c2 * outflow_prev, 0.0)


class LinearReservoirRouter:
    """Muskingum-style linear-reservoir cascade -- the cheap alternative to
    :class:`LocalInertialRouter`.

    Each reach is one linear store, ``S = K Q``, solved analytically over the
    step:

        Q_out(t+dt) = Q_out(t) e^(-dt/K) + I (1 - e^(-dt/K))

    ``K = length / celerity`` with celerity from Manning at bankfull, times
    ``k_mult``. Reaches are marched headwater-to-outlet in topological order, so
    an inflow propagates the whole network within a single daily step.

    Why this exists
    ---------------
    It is unconditionally stable, so there is no Courant condition and no
    sub-stepping: one evaluation per reach per day against ~920 for the
    local-inertial solver. That is the difference between 25 minutes and well
    under a minute per simulated year, which makes wide parameter searches
    affordable. MGB-IPH itself offers Muskingum-Cunge as its non-hydrodynamic
    routing option, so this is a documented simplification rather than an
    invention.

    What it gives up
    ----------------
    Everything that depends on water-surface slope: backwater, floodplain
    storage and attenuation, and any flow reversal. Expect it to under-attenuate
    flood peaks and to do worst exactly where the hydrodynamic solver earns its
    cost -- the low-gradient lower Magdalena and the Depresion Momposina. Use it
    to explore parameter space; confirm the chosen parameters with the
    hydrodynamic router before reporting them.

    Depth is inferred from discharge by inverting Manning rather than tracked as
    a state, so ``depth_mean`` here is a diagnostic, not a solved variable. The
    sediment module reads it for flooded area, which is another reason not to
    take floodplain deposition from a run made with this router.
    """

    def __init__(self, network, k_mult: float = 1.0, min_celerity_ms: float = 0.15,
                 max_celerity_ms: float = 5.0) -> None:
        self.net = network
        n = network.n
        self._order = np.asarray(network.order, dtype=np.int64)
        self._down = np.asarray(network.downstream, dtype=np.int64)

        # Bankfull Manning celerity, c = (1/n) R^(2/3) sqrt(S), then c_wave ~ 5/3 c
        h = np.maximum(network.depth_m, 0.05)
        w = np.maximum(network.width_m, 1.0)
        r_h = (w * h) / (w + 2.0 * h)
        slope = np.maximum(network.slope, 1e-5)
        v = (1.0 / np.maximum(network.manning, 1e-3)) * r_h ** (2.0 / 3.0) * np.sqrt(slope)
        celerity = np.clip((5.0 / 3.0) * v, min_celerity_ms, max_celerity_ms)

        self.k_s = np.maximum(network.length_m / celerity, 60.0) * float(k_mult)
        self._w = w
        self._slope = slope
        self._n_reaches = n

    def _depth_from_q(self, q: np.ndarray) -> np.ndarray:
        """Invert Manning for a wide rectangular channel: h = (q n / (w sqrt S))^(3/5)."""
        q = np.maximum(q, 0.0)
        return ((q * np.maximum(self.net.manning, 1e-3))
                / (self._w * np.sqrt(self._slope))) ** 0.6

    def advance(self, state: RoutingState, lateral_inflow_m3s: np.ndarray,
                dt_total_s: float, dt_target_s: float) -> dict[str, np.ndarray]:
        """Route one hydrological step. ``dt_target_s`` is ignored -- no sub-stepping."""
        dt = float(dt_total_s)
        q_prev = np.asarray(state.discharge_m3s, dtype=float)
        lat = np.asarray(lateral_inflow_m3s, dtype=float)

        decay = np.exp(-dt / self.k_s)
        q_out = np.zeros(self._n_reaches, dtype=float)
        inflow = lat.copy()

        # Headwater to outlet: a reach's upstream inflow is already final when
        # reached, so one pass routes the whole network.
        for i in self._order:
            q_out[i] = q_prev[i] * decay[i] + inflow[i] * (1.0 - decay[i])
            d = self._down[i]
            if d >= 0:
                inflow[d] += q_out[i]

        depth = self._depth_from_q(q_out)
        state.discharge_m3s = q_out
        state.depth_m = depth
        # Storage implied by the linear reservoir, so the sediment module still
        # receives a volume consistent with the discharge it is given.
        state.volume_m3 = self.k_s * q_out

        return {
            "q_mean": q_out,
            "q_max": q_out,
            "depth_mean": depth,
            "depth_max": depth,
            "volume_end": state.volume_m3.copy(),
            "n_substeps": np.asarray([1], dtype=np.int64),
        }
