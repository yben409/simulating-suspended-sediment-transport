"""MGB-IPH vertical water balance and the three linear reservoirs.

Structure (Collischonn et al. 2007; Pontes et al. 2017)
-------------------------------------------------------
Every unit catchment ``i`` is subdivided into HRUs ``j`` with area fraction
``f[i, j]``. For each (i, j) the model keeps one state, the root-zone storage
``W`` [mm], and resolves, per daily step:

1. canopy interception and its evaporation,
2. saturation-excess surface runoff ``Dsup`` from a variable contributing area,
3. actual evapotranspiration ``ET`` from the root zone,
4. subsurface (interflow) drainage ``Dint`` -- Brooks-Corey,
5. percolation to groundwater ``Dbas``,
6. capillary rise ``Dcap`` back from groundwater into a dry root zone.

The three flux components are then aggregated to the unit-catchment scale and
delayed by three linear reservoirs (surface, subsurface, groundwater) before
entering the river network.

Everything is vectorised over ``(n_catchments, n_hru)``; there is no Python
loop over space, only over time.

Sign convention: all fluxes are positive-down/out except ``Dcap``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MM_TO_M = 1.0e-3
SECONDS_PER_DAY = 86400.0


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------


@dataclass
class HRUParameters:
    """Per-HRU parameter arrays, each of shape ``(n_hru,)``.

    Built from ``config/hru_params_*.yaml`` by :func:`from_config`.
    """

    wm: np.ndarray          # max root-zone storage [mm]
    b: np.ndarray           # contributing-area shape exponent [-]
    kbas: np.ndarray        # percolation to groundwater at saturation [mm/day]
    kint: np.ndarray        # interflow at saturation [mm/day]
    xl: np.ndarray          # Brooks-Corey pore size index [-]
    cap: np.ndarray         # max capillary rise [mm/day]
    wc: np.ndarray          # residual storage fraction of wm [-]
    albedo: np.ndarray
    lai: np.ndarray
    z0: np.ndarray
    rs: np.ndarray
    c_musle: np.ndarray
    names: list[str] = field(default_factory=list)
    ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = self.wm.size
        for fname in ("b", "kbas", "kint", "xl", "cap", "wc",
                      "albedo", "lai", "z0", "rs", "c_musle"):
            arr = getattr(self, fname)
            if arr.size != n:
                raise ValueError(f"HRUParameters.{fname} has size {arr.size}, expected {n}")
        if np.any(self.wm <= 0):
            raise ValueError("wm must be strictly positive for every HRU")
        if np.any((self.wc < 0) | (self.wc >= 1)):
            raise ValueError("wc must lie in [0, 1)")
        if np.any(self.xl <= 0):
            raise ValueError("xl must be strictly positive")

    @property
    def n_hru(self) -> int:
        return int(self.wm.size)

    @property
    def wc_mm(self) -> np.ndarray:
        """Residual storage in mm."""
        return self.wc * self.wm

    def scaled(self, **multipliers: float) -> HRUParameters:
        """Return a copy with global multipliers applied (used by the calibrator).

        >>> params.scaled(wm_mult=1.4, kint_mult=0.6)
        """
        kwargs = {}
        for fname in ("wm", "b", "kbas", "kint", "xl", "cap", "wc",
                      "albedo", "lai", "z0", "rs", "c_musle"):
            mult = multipliers.get(f"{fname}_mult", 1.0)
            kwargs[fname] = getattr(self, fname) * mult
        kwargs["wc"] = np.clip(kwargs["wc"], 0.0, 0.95)
        return HRUParameters(names=list(self.names), ids=self.ids, **kwargs)


def from_config(hru_config: dict) -> HRUParameters:
    """Build :class:`HRUParameters` from the parsed ``hru_params_*.yaml`` tree."""
    hrus = hru_config.get("hrus")
    if not hrus:
        raise ValueError("HRU config contains no 'hrus' list")

    def col(key: str, default: float | None = None) -> np.ndarray:
        out = []
        for h in hrus:
            if key not in h:
                if default is None:
                    raise ValueError(f"HRU {h.get('name', h.get('id'))} is missing '{key}'")
                out.append(default)
            else:
                out.append(float(h[key]))
        return np.asarray(out, dtype=float)

    return HRUParameters(
        wm=col("wm"),
        b=col("b"),
        kbas=col("kbas"),
        kint=col("kint"),
        xl=col("xl"),
        cap=col("cap", 0.0),
        wc=col("wc", 0.1),
        albedo=col("albedo", 0.15),
        lai=col("lai", 3.0),
        z0=col("z0", 0.1),
        rs=col("rs", 70.0),
        c_musle=col("c_musle", 0.01),
        names=[str(h.get("name", f"hru{h.get('id', i)}")) for i, h in enumerate(hrus)],
        ids=np.asarray([int(h.get("id", i + 1)) for i, h in enumerate(hrus)]),
    )


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------


@dataclass
class SoilState:
    """Mutable model state. ``w`` and ``canopy`` are ``(n_cat, n_hru)``."""

    w: np.ndarray            # root-zone storage [mm]
    canopy: np.ndarray       # canopy interception storage [mm]
    v_surface: np.ndarray    # surface linear reservoir volume [m3], (n_cat,)
    v_subsurface: np.ndarray
    v_groundwater: np.ndarray

    @classmethod
    def initialise(
        cls,
        n_cat: int,
        params: HRUParameters,
        saturation: float = 0.5,
        baseflow_mm: float = 0.5,
        area_m2: np.ndarray | None = None,
    ) -> SoilState:
        """Start every HRU at a fraction of its capacity.

        A 0.5 saturation with a one-year warm-up is enough to forget the initial
        condition in a tropical basin; check it with
        ``scripts/05_calibrate_hydrology.py --warmup-sensitivity``.
        """
        w = np.tile(params.wm * float(saturation), (n_cat, 1))
        canopy = np.zeros((n_cat, params.n_hru), dtype=float)
        if area_m2 is None:
            v_gw = np.zeros(n_cat, dtype=float)
        else:
            v_gw = baseflow_mm * MM_TO_M * np.asarray(area_m2, dtype=float)
        return cls(
            w=w,
            canopy=canopy,
            v_surface=np.zeros(n_cat, dtype=float),
            v_subsurface=np.zeros(n_cat, dtype=float),
            v_groundwater=v_gw,
        )

    def copy(self) -> SoilState:
        return SoilState(
            w=self.w.copy(),
            canopy=self.canopy.copy(),
            v_surface=self.v_surface.copy(),
            v_subsurface=self.v_subsurface.copy(),
            v_groundwater=self.v_groundwater.copy(),
        )


@dataclass
class WaterBalanceFluxes:
    """Daily fluxes returned by :func:`step`. Arrays are ``(n_cat, n_hru)``
    except the reservoir outflows, which are ``(n_cat,)``."""

    dsup: np.ndarray          # surface runoff [mm]
    dint: np.ndarray          # interflow [mm]
    dbas: np.ndarray          # percolation to groundwater [mm]
    et: np.ndarray            # actual ET from the root zone [mm]
    et_canopy: np.ndarray     # interception evaporation [mm]
    dcap: np.ndarray          # capillary rise [mm]
    throughfall: np.ndarray   # precipitation reaching the soil [mm]
    q_surface: np.ndarray     # reservoir outflow [m3/s]
    q_subsurface: np.ndarray
    q_groundwater: np.ndarray
    residual: np.ndarray      # mass-balance residual [mm], diagnostic


# ---------------------------------------------------------------------------
# process equations
# ---------------------------------------------------------------------------


def interception(
    precip: np.ndarray,
    canopy: np.ndarray,
    etp: np.ndarray,
    lai: np.ndarray,
    storage_per_lai: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canopy interception.

    Returns ``(throughfall, canopy_new, evaporated)`` in mm.

    Interception is filled first and evaporated at the *potential* rate; the
    energy it consumes is subtracted from the ETp available to the root zone.
    """
    smax = storage_per_lai * np.asarray(lai, dtype=float)
    filled = np.minimum(precip, np.maximum(smax - canopy, 0.0))
    canopy_wet = canopy + filled
    throughfall = precip - filled

    evaporated = np.minimum(canopy_wet, etp)
    canopy_new = canopy_wet - evaporated
    return throughfall, canopy_new, evaporated


def surface_runoff(
    throughfall: np.ndarray,
    w: np.ndarray,
    wm: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Saturation-excess surface runoff from a variable contributing area [mm].

    Xinanjiang / ARNO formulation as implemented in MGB-IPH. With the
    equivalent storage depth

        i0 = Wm * [ 1 - (1 - W/Wm)^(1/(1+b)) ]

    the runoff over a step of rainfall ``P`` is

        Dsup = P - (Wm - W)                          if i0 + P >= Wm
        Dsup = P - (Wm - W) + Wm*[1 - (i0+P)/Wm]^(1+b)   otherwise

    The second branch reduces exactly to ``Dsup = 0`` at ``P = 0``, which is the
    property that makes the scheme mass conserving -- worth keeping in mind if
    the exponent placement is ever changed.
    """
    p = np.maximum(np.asarray(throughfall, dtype=float), 0.0)
    wm = np.asarray(wm, dtype=float)
    b = np.maximum(np.asarray(b, dtype=float), 1e-6)

    sat = np.clip(w / wm, 0.0, 1.0)
    deficit = wm * (1.0 - sat)

    i0 = wm * (1.0 - np.power(1.0 - sat, 1.0 / (1.0 + b)))
    over = (i0 + p) >= wm

    partial = wm * np.power(np.clip(1.0 - (i0 + p) / wm, 0.0, 1.0), 1.0 + b)
    dsup = np.where(over, p - deficit, p - deficit + partial)

    # Numerical guard: never negative, never more than the water available.
    return np.clip(dsup, 0.0, p)


def interflow(
    w: np.ndarray,
    wm: np.ndarray,
    wc_mm: np.ndarray,
    kint: np.ndarray,
    xl: np.ndarray,
) -> np.ndarray:
    """Subsurface drainage [mm/day], Brooks-Corey.

        Dint = Kint * ( (W - Wc) / (Wm - Wc) ) ** (3 + 2/lambda)
    """
    span = np.maximum(wm - wc_mm, 1e-6)
    rel = np.clip((w - wc_mm) / span, 0.0, 1.0)
    exponent = 3.0 + 2.0 / np.maximum(xl, 1e-3)
    return kint * np.power(rel, exponent)


def percolation(
    w: np.ndarray,
    wm: np.ndarray,
    wc_mm: np.ndarray,
    kbas: np.ndarray,
) -> np.ndarray:
    """Percolation to the groundwater reservoir [mm/day], linear above ``wc``."""
    span = np.maximum(wm - wc_mm, 1e-6)
    rel = np.clip((w - wc_mm) / span, 0.0, 1.0)
    return kbas * rel


def capillary_rise(
    w: np.ndarray,
    wc_mm: np.ndarray,
    cap: np.ndarray,
) -> np.ndarray:
    """Capillary rise from groundwater into a dry root zone [mm/day]."""
    deficit = np.clip((wc_mm - w) / np.maximum(wc_mm, 1e-6), 0.0, 1.0)
    return cap * deficit


def actual_et(
    etp_remaining: np.ndarray,
    w: np.ndarray,
    wm: np.ndarray,
) -> np.ndarray:
    """Actual ET [mm/day]: potential rate reduced linearly by soil wetness."""
    return np.maximum(etp_remaining, 0.0) * np.clip(w / np.maximum(wm, 1e-6), 0.0, 1.0)


# ---------------------------------------------------------------------------
# one daily step
# ---------------------------------------------------------------------------


def step(
    state: SoilState,
    precip: np.ndarray,
    etp: np.ndarray,
    params: HRUParameters,
    hru_fraction: np.ndarray,
    area_m2: np.ndarray,
    tks_s: np.ndarray,
    tki_s: np.ndarray,
    tkb_s: np.ndarray,
    dt_s: float = SECONDS_PER_DAY,
) -> WaterBalanceFluxes:
    """Advance the vertical balance and the three reservoirs by one step.

    Parameters
    ----------
    state
        Mutated in place.
    precip, etp
        ``(n_cat, n_hru)`` or ``(n_cat, 1)`` broadcastable, in mm/step.
    hru_fraction
        ``(n_cat, n_hru)`` area fractions; each row should sum to 1.
    area_m2
        ``(n_cat,)`` unit-catchment areas.
    tks_s, tki_s, tkb_s
        ``(n_cat,)`` residence times [s] of the surface, subsurface and
        groundwater reservoirs.

    Returns
    -------
    WaterBalanceFluxes
    """
    wm = params.wm[None, :]
    wc_mm = params.wc_mm[None, :]

    w0 = state.w
    precip = np.broadcast_to(np.asarray(precip, dtype=float), w0.shape)
    etp = np.broadcast_to(np.asarray(etp, dtype=float), w0.shape)

    # 1. interception -------------------------------------------------------
    throughfall, canopy_new, et_canopy = interception(
        precip, state.canopy, etp, params.lai[None, :]
    )
    etp_left = np.maximum(etp - et_canopy, 0.0)

    # 2. saturation-excess surface runoff -----------------------------------
    dsup = surface_runoff(throughfall, w0, wm, params.b[None, :])
    infiltration = throughfall - dsup
    w = w0 + infiltration

    # 3-6. losses evaluated on the post-infiltration storage ----------------
    et = actual_et(etp_left, w, wm)
    dint = interflow(w, wm, wc_mm, params.kint[None, :], params.xl[None, :])
    dbas = percolation(w, wm, wc_mm, params.kbas[None, :])
    dcap = capillary_rise(w, wc_mm, params.cap[None, :])

    # Scale the outgoing fluxes down if together they would empty the store.
    # Doing this jointly (rather than clipping each in turn) preserves their
    # relative magnitudes, which matters because Dsup/Dint/Dbas feed different
    # reservoirs with very different residence times.
    demand = et + dint + dbas
    available = np.maximum(w, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(demand > available, available / np.maximum(demand, 1e-12), 1.0)
    et *= scale
    dint *= scale
    dbas *= scale

    # Capillary rise cannot exceed what the groundwater reservoir holds.
    cell_area = np.asarray(area_m2, dtype=float)[:, None] * hru_fraction
    dcap_vol = dcap * MM_TO_M * cell_area                      # m3
    dcap_total = dcap_vol.sum(axis=1)
    gw_available = np.maximum(state.v_groundwater, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap_scale = np.where(
            dcap_total > gw_available, gw_available / np.maximum(dcap_total, 1e-12), 1.0
        )
    dcap = dcap * cap_scale[:, None]
    dcap_vol = dcap * MM_TO_M * cell_area

    w = w - et - dint - dbas + dcap
    w = np.clip(w, 0.0, np.broadcast_to(wm, w.shape))

    state.w = w
    state.canopy = canopy_new

    # mass-balance diagnostic ----------------------------------------------
    residual = (w - w0) - (precip - et_canopy - dsup - et - dint - dbas + dcap)

    # 7. linear reservoirs --------------------------------------------------
    # Areal fluxes [mm] -> volumes [m3], summed over HRUs.
    vol_sup = (dsup * MM_TO_M * cell_area).sum(axis=1)
    vol_int = (dint * MM_TO_M * cell_area).sum(axis=1)
    vol_bas = (dbas * MM_TO_M * cell_area).sum(axis=1)
    vol_cap = dcap_vol.sum(axis=1)

    q_sup = _linear_reservoir(state.v_surface, vol_sup, tks_s, dt_s)
    q_int = _linear_reservoir(state.v_subsurface, vol_int, tki_s, dt_s)
    q_bas = _linear_reservoir(state.v_groundwater, vol_bas, tkb_s, dt_s, withdrawal=vol_cap)

    state.v_surface, q_surface = q_sup
    state.v_subsurface, q_subsurface = q_int
    state.v_groundwater, q_groundwater = q_bas

    return WaterBalanceFluxes(
        dsup=dsup,
        dint=dint,
        dbas=dbas,
        et=et,
        et_canopy=et_canopy,
        dcap=dcap,
        throughfall=throughfall,
        q_surface=q_surface,
        q_subsurface=q_subsurface,
        q_groundwater=q_groundwater,
        residual=residual,
    )


def _linear_reservoir(
    volume: np.ndarray,
    inflow_volume: np.ndarray,
    residence_time_s: np.ndarray,
    dt_s: float,
    withdrawal: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical linear-reservoir step.

    With constant inflow rate ``I = inflow_volume / dt`` over the step and
    ``Q = V / T``, the exact solution of ``dV/dt = I - V/T`` is

        V(t+dt) = V(t)*exp(-dt/T) + I*T*(1 - exp(-dt/T))

    The analytical form is used instead of explicit Euler so that a residence
    time shorter than the step (fast surface response in steep Andean
    headwaters) stays stable and mass conserving.

    Returns ``(new_volume, mean_outflow_m3s)``.
    """
    v = np.maximum(np.asarray(volume, dtype=float) - np.asarray(withdrawal, dtype=float), 0.0)
    inflow_volume = np.maximum(np.asarray(inflow_volume, dtype=float), 0.0)
    t = np.maximum(np.asarray(residence_time_s, dtype=float), dt_s * 1e-3)

    decay = np.exp(-dt_s / t)
    rate = inflow_volume / dt_s
    v_new = v * decay + rate * t * (1.0 - decay)

    # Outflow from continuity, so mass balance holds to machine precision.
    outflow_volume = v + inflow_volume - v_new
    return v_new, np.maximum(outflow_volume, 0.0) / dt_s
