"""MUSLE soil-loss module -- Eq. (1) of Fagundes et al. (2026).

    Sed = alpha * (Qsur * qpeak * A)^beta * K * C * P * LS2D            [t/day]

    Qsur   specific surface runoff volume            [mm/day]
    qpeak  peak runoff rate                          [m3/s]
    A      unit-catchment area                       [ha]
    K      soil erodibility                          [t m2 h / (m3 t cm)]
    C      cover and management factor               [-]
    P      conservation practice factor              [-]
    LS2D   bidimensional topographic factor          [-]
    alpha, beta   fit coefficients, originally 11.8 and 0.56 (Williams 1975)

Erosion triggers
----------------
MGB-SED has no explicit mass-movement process, yet more than 15,000 landslides
delivered much of the sediment in the paper's 2024 event. The authors handled
this by making ``alpha``/``beta`` conditional on daily rainfall *and* the
topographic factor (their Table 1): above both thresholds, alpha is multiplied
by 5-25x. :class:`TriggerSet` reproduces that mechanism.

This is a calibration device standing in for a physical process, and the paper
is explicit that it is a source of uncertainty. Treat fitted multipliers as
basin-specific, never transferable -- in particular the Guaiba values must not
be reused for the Magdalena. ``scripts/06_fit_triggers.py`` fits them here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HA_PER_M2 = 1.0e-4
SECONDS_PER_HOUR = 3600.0


# ---------------------------------------------------------------------------
# soil erodibility
# ---------------------------------------------------------------------------


def erodibility_sharpley_williams(
    sand_pct: np.ndarray,
    silt_pct: np.ndarray,
    clay_pct: np.ndarray,
    organic_carbon_pct: np.ndarray,
) -> np.ndarray:
    """Soil erodibility factor K, EPIC formulation (Sharpley & Williams, 1990).

    This is the estimator the paper used, driven by the HRU soil texture. The
    leading 0.1317 converts the original US customary units to SI
    [t m2 h / (m3 t cm)].

    All inputs in percent (0-100); returns K with the same shape.
    """
    san = np.clip(np.asarray(sand_pct, dtype=float), 0.0, 100.0)
    sil = np.clip(np.asarray(silt_pct, dtype=float), 0.0, 100.0)
    cla = np.clip(np.asarray(clay_pct, dtype=float), 0.0, 100.0)
    orgc = np.clip(np.asarray(organic_carbon_pct, dtype=float), 0.0, 100.0)

    # texture term
    f_texture = 0.2 + 0.3 * np.exp(-0.0256 * san * (1.0 - sil / 100.0))
    # silt/clay ratio term
    f_silt = np.power(sil / np.maximum(cla + sil, 1e-6), 0.3)
    # organic carbon reduces erodibility
    f_orgc = 1.0 - 0.25 * orgc / (orgc + np.exp(3.72 - 2.95 * orgc))
    # coarse-fragment / high-sand term
    sn1 = 1.0 - san / 100.0
    f_sand = 1.0 - 0.7 * sn1 / (sn1 + np.exp(-5.51 + 22.9 * sn1))

    return np.maximum(0.1317 * f_texture * f_silt * f_orgc * f_sand, 0.0)


def ls_factor_2d(
    flow_accumulation_m2: np.ndarray,
    cell_size_m: float,
    slope_radians: np.ndarray,
    aspect_factor: np.ndarray | float = 1.0,
    m: float = 0.4,
) -> np.ndarray:
    """Bidimensional topographic factor LS2D on a raster.

    Slope length L follows Desmet & Govers (1996), which replaces the 1-D slope
    length with an upslope contributing area so it works on real terrain:

        L = ( (A + D^2)^(m+1) - A^(m+1) ) / ( D^(m+2) * x^m * 22.13^m )

    Slope steepness S follows Wischmeier & Smith (1978):

        S = 65.41 sin^2(theta) + 4.56 sin(theta) + 0.065

    ``aspect_factor`` is the ``x = |sin a| + |cos a|`` directional term; pass 1.0
    to ignore aspect. Returns the raster LS2D, which
    :func:`aggregate_ls_to_catchments` then averages per unit catchment.
    """
    a_in = np.maximum(np.asarray(flow_accumulation_m2, dtype=float), 0.0)
    d = float(cell_size_m)
    x = np.maximum(np.asarray(aspect_factor, dtype=float), 1e-6)

    numerator = np.power(a_in + d * d, m + 1.0) - np.power(a_in, m + 1.0)
    denominator = np.power(d, m + 2.0) * np.power(x, m) * np.power(22.13, m)
    L = numerator / np.maximum(denominator, 1e-12)

    theta = np.asarray(slope_radians, dtype=float)
    S = 65.41 * np.sin(theta) ** 2 + 4.56 * np.sin(theta) + 0.065

    return np.maximum(L * S, 0.0)


def aggregate_ls_to_catchments(
    ls_raster: np.ndarray,
    catchment_raster: np.ndarray,
    n_catchments: int,
    statistic: str = "mean",
) -> np.ndarray:
    """Reduce a raster LS2D to one value per unit catchment.

    Two different aggregates are needed, and confusing them is a catastrophic
    scaling error:

    ``statistic="mean"`` -- **the value that multiplies Eq. (1).** Dimensionless
        and O(1-30), like the classical USLE LS factor. This is the only correct
        choice for the sediment yield: the yield is already proportional to HRU
        area through the ``(Qsur*qpeak*A)`` term, so multiplying by a *sum* over
        cells double-counts area and inflates the load by three to four orders
        of magnitude.

    ``statistic="sum"`` -- the aggregate the paper's Table 1 **trigger
        thresholds** are stated against. Values of 40,000-300,000 are only
        reachable by summing cell LS values over a catchment.

    :class:`mgbsed.model.basin.BasinData` therefore carries both: ``ls2d``
    (mean, for the equation) and ``ls2d_trigger`` (sum, for the thresholds).
    """
    ls = np.asarray(ls_raster, dtype=float).ravel()
    cat = np.asarray(catchment_raster).ravel().astype(np.int64)

    valid = (cat >= 0) & (cat < n_catchments) & np.isfinite(ls)
    ls, cat = ls[valid], cat[valid]

    totals = np.bincount(cat, weights=ls, minlength=n_catchments)
    if statistic == "sum":
        return totals
    counts = np.bincount(cat, minlength=n_catchments)
    if statistic == "mean":
        return totals / np.maximum(counts, 1)
    raise ValueError(f"unsupported statistic: {statistic!r} (use 'sum' or 'mean')")


# ---------------------------------------------------------------------------
# peak runoff rate
# ---------------------------------------------------------------------------


def peak_runoff_rate(
    surface_runoff_mm: np.ndarray,
    area_km2: np.ndarray,
    tconc_s: np.ndarray,
    alpha_tc: float = 0.5,
) -> np.ndarray:
    """Peak runoff rate qpeak [m3/s] (modified rational method, as in SWAT).

        qpeak = alpha_tc * Qsur * A / (3.6 * tconc)

    with Qsur in mm, A in km2 and tconc in hours; 3.6 converts mm.km2/h to m3/s.

    ``alpha_tc`` is the fraction of the daily rainfall that falls within the
    time of concentration. It is the single most influential MUSLE input after
    ``alpha`` itself: qpeak enters Eq. (1) inside the ``beta`` power, so a factor
    2 error in alpha_tc moves the yield by ~2^0.56 = 1.5x. Worth calibrating,
    not assuming.
    """
    qsur = np.maximum(np.asarray(surface_runoff_mm, dtype=float), 0.0)
    area = np.maximum(np.asarray(area_km2, dtype=float), 1e-6)
    tc_h = np.maximum(np.asarray(tconc_s, dtype=float) / SECONDS_PER_HOUR, 0.05)
    return float(alpha_tc) * qsur * area / (3.6 * tc_h)


# ---------------------------------------------------------------------------
# erosion triggers
# ---------------------------------------------------------------------------


@dataclass
class TriggerRule:
    """One row of the paper's Table 1."""

    p_mm: float
    ls2d: float
    alpha_mult: float = 1.0
    beta_mult: float = 1.0
    subbasin: str | None = None

    def __post_init__(self) -> None:
        if self.alpha_mult <= 0 or self.beta_mult <= 0:
            raise ValueError("trigger multipliers must be positive")


@dataclass
class TriggerSet:
    """Ordered collection of trigger rules.

    Semantics, matching the paper's table: rules are evaluated in order and the
    **last** matching rule wins for a given catchment-day. Ordering the rules
    from least to most severe therefore makes the most extreme applicable rule
    take effect -- which is how the Mucum 5x/10x and Barca do Cai 0.95-0.87
    ladders are meant to behave.
    """

    rules: list[TriggerRule] = field(default_factory=list)
    enabled: bool = True

    @classmethod
    def from_config(cls, musle_config: dict) -> TriggerSet:
        trig = (musle_config or {}).get("triggers", {}) or {}
        rules = [
            TriggerRule(
                p_mm=float(r["p_mm"]),
                ls2d=float(r["ls2d"]),
                alpha_mult=float(r.get("alpha_mult", 1.0)),
                beta_mult=float(r.get("beta_mult", 1.0)),
                subbasin=r.get("subbasin"),
            )
            for r in trig.get("rules", [])
        ]
        # Sort by severity so "last match wins" resolves to the strongest rule.
        rules.sort(key=lambda r: (r.p_mm, r.ls2d))
        return cls(rules=rules, enabled=bool(trig.get("enabled", True)))

    def multipliers(
        self,
        precip_mm: np.ndarray,
        ls2d: np.ndarray,
        subbasin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-catchment ``(alpha_mult, beta_mult)`` for one day.

        Shapes follow ``precip_mm``.
        """
        p = np.asarray(precip_mm, dtype=float)
        ls = np.asarray(ls2d, dtype=float)
        a_mult = np.ones_like(p)
        b_mult = np.ones_like(p)

        if not self.enabled:
            return a_mult, b_mult

        for rule in self.rules:
            hit = (p > rule.p_mm) & (ls > rule.ls2d)
            if rule.subbasin is not None:
                if subbasin is None:
                    # A sub-basin-scoped rule with no sub-basin map would apply
                    # basin-wide; refuse rather than silently over-erode.
                    raise ValueError(
                        f"trigger rule scoped to sub-basin {rule.subbasin!r} but no "
                        "subbasin array was provided"
                    )
                hit &= np.asarray(subbasin) == rule.subbasin
            a_mult = np.where(hit, rule.alpha_mult, a_mult)
            b_mult = np.where(hit, rule.beta_mult, b_mult)

        return a_mult, b_mult

    def summary(self) -> str:
        if not self.enabled or not self.rules:
            return "triggers disabled"
        lines = ["  P(mm)   LS2D      alpha_x  beta_x   sub-basin"]
        for r in self.rules:
            lines.append(
                f"  >{r.p_mm:<6.0f} >{r.ls2d:<9.0f} {r.alpha_mult:<8.2f} "
                f"{r.beta_mult:<8.3f} {r.subbasin or '(all)'}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# the equation itself
# ---------------------------------------------------------------------------


@dataclass
class MusleParameters:
    alpha: float = 11.8
    beta: float = 0.56
    p_factor: float = 1.0
    alpha_tc: float = 0.5

    @classmethod
    def from_config(cls, musle_config: dict) -> MusleParameters:
        m = musle_config or {}
        return cls(
            alpha=float(m.get("alpha", 11.8)),
            beta=float(m.get("beta", 0.56)),
            p_factor=float(m.get("p_factor", 1.0)),
            alpha_tc=float(m.get("alpha_tc", 0.5)),
        )


def musle_yield(
    surface_runoff_mm: np.ndarray,
    area_m2: np.ndarray,
    tconc_s: np.ndarray,
    k_factor: np.ndarray,
    c_factor: np.ndarray,
    ls2d: np.ndarray,
    params: MusleParameters,
    alpha_mult: np.ndarray | float = 1.0,
    beta_mult: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Sediment yield [t/day] per (catchment, HRU).

    Broadcasting contract
    ---------------------
    ``surface_runoff_mm``, ``k_factor`` and ``c_factor`` are ``(n_cat, n_hru)``
    (or broadcastable); ``area_m2``, ``tconc_s``, ``ls2d``, ``alpha_mult`` and
    ``beta_mult`` are ``(n_cat, 1)``. ``area_m2`` must be the **HRU** area
    within the catchment, not the whole catchment area, so that the yields sum
    correctly.

    Note on units: Eq. (1) wants area in hectares for the ``(Qsur*qpeak*A)``
    group but qpeak is conventionally computed with area in km2. Both
    conversions are applied here explicitly -- getting this wrong is a silent
    factor-of-100 error in the sediment budget.
    """
    qsur = np.maximum(np.asarray(surface_runoff_mm, dtype=float), 0.0)
    area_m2 = np.asarray(area_m2, dtype=float)

    area_ha = area_m2 * HA_PER_M2
    area_km2 = area_m2 * 1.0e-6

    qpeak = peak_runoff_rate(qsur, area_km2, tconc_s, params.alpha_tc)

    energy = qsur * qpeak * area_ha
    beta = params.beta * np.asarray(beta_mult, dtype=float)
    alpha = params.alpha * np.asarray(alpha_mult, dtype=float)

    # 0^beta is 0 but numpy warns on 0**fractional with a zero base under
    # errstate; guard the base instead of suppressing the warning.
    yield_t = alpha * np.power(np.maximum(energy, 0.0), beta)
    yield_t = yield_t * k_factor * c_factor * params.p_factor * ls2d

    return np.where(energy > 0.0, np.maximum(yield_t, 0.0), 0.0)


def split_into_classes(
    yield_t: np.ndarray,
    clay_fraction: np.ndarray,
    silt_fraction: np.ndarray,
) -> dict[str, np.ndarray]:
    """Partition the MUSLE yield into the routed suspended classes.

    Returns ``{"clay": ..., "silt": ...}`` in t/day. The residual sand fraction
    is deliberately dropped: it moves as bedload, the model has no calibration
    data for it, and the paper excluded it too. That means the reported budget is
    a *suspended* budget and understates total sediment -- state this whenever
    the totals are quoted.
    """
    y = np.asarray(yield_t, dtype=float)
    return {
        "clay": y * np.asarray(clay_fraction, dtype=float),
        "silt": y * np.asarray(silt_fraction, dtype=float),
    }
