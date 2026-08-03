"""Goodness-of-fit metrics.

The paper reports KGE for suspended sediment concentration and, for the remote
sensing comparison, the median symmetric accuracy (epsilon), the symmetric
signed bias (beta), MAPE and Pearson R (Pahlevan et al. 2022). All of those are
implemented here so the numbers we produce are directly comparable to its
Figs. 6, 7 and 9 and to the KGE range quoted in its conclusions (-0.26 to 0.44).

Every function drops pairs where either series is NaN and returns ``np.nan``
when too few pairs remain, rather than raising -- a station with three
observations should degrade a summary table, not abort a calibration run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PAIRS = 3


def _align(obs, sim) -> tuple[np.ndarray, np.ndarray]:
    """Align two series/arrays on their common finite entries.

    Accepts pandas objects (aligned on index -- important, because observed SSC
    is sparse and irregular) or bare arrays (aligned positionally).
    """
    if isinstance(obs, pd.Series) and isinstance(sim, pd.Series):
        joined = pd.concat([obs.rename("obs"), sim.rename("sim")], axis=1, join="inner")
        o = joined["obs"].to_numpy(dtype=float)
        s = joined["sim"].to_numpy(dtype=float)
    else:
        o = np.asarray(obs, dtype=float).ravel()
        s = np.asarray(sim, dtype=float).ravel()
        if o.size != s.size:
            raise ValueError(f"length mismatch: obs {o.size} vs sim {s.size}")

    mask = np.isfinite(o) & np.isfinite(s)
    return o[mask], s[mask]


# ---------------------------------------------------------------------------
# efficiency criteria
# ---------------------------------------------------------------------------


def kge(obs, sim, decompose: bool = False):
    """Kling-Gupta Efficiency (Gupta et al. 2009).

        KGE = 1 - sqrt( (r-1)^2 + (alpha-1)^2 + (beta-1)^2 )

    with ``r`` correlation, ``alpha = sd_sim/sd_obs`` (variability) and
    ``beta = mean_sim/mean_obs`` (bias). Perfect = 1. Note KGE = -0.41, not 0,
    is the "mean of observations" benchmark -- the paper's -0.26 at Barca do Cai
    is poor but not meaningless, which is why they also inspected the series
    visually.

    Returns the scalar, or ``(kge, r, alpha, beta)`` when ``decompose``.
    """
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS:
        return (np.nan,) * 4 if decompose else np.nan

    mu_o, mu_s = o.mean(), s.mean()
    sd_o, sd_s = o.std(ddof=0), s.std(ddof=0)
    if sd_o == 0 or mu_o == 0:
        return (np.nan,) * 4 if decompose else np.nan

    r = float(np.corrcoef(o, s)[0, 1]) if sd_s > 0 else 0.0
    alpha = float(sd_s / sd_o)
    beta = float(mu_s / mu_o)
    value = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return (value, r, alpha, beta) if decompose else value


def _safe_log(x, eps):
    """log of a clipped array -- routing can emit tiny negative discharges.

    Clipping rather than propagating NaN: a transient -1e-9 m3/s in the
    local-inertial solver is numerical noise, not a physical value, and letting it
    become NaN would silently drop that day from every metric.
    """
    return np.log(np.maximum(np.asarray(x, dtype=float), 0.0) + eps)


def kge_log(obs, sim, epsilon: float | None = None) -> float:
    """KGE on log-transformed series -- weights low flows / low concentrations.

    ``epsilon`` defaults to 1% of the mean observation, the usual choice for
    handling zeros without letting the offset dominate.
    """
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS:
        return np.nan
    eps = epsilon if epsilon is not None else max(0.01 * float(np.mean(o)), 1e-6)
    return kge(_safe_log(o, eps), _safe_log(s, eps))


def nse(obs, sim) -> float:
    """Nash-Sutcliffe Efficiency."""
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS:
        return np.nan
    denom = float(np.sum((o - o.mean()) ** 2))
    if denom == 0:
        return np.nan
    return float(1.0 - np.sum((o - s) ** 2) / denom)


def log_nse(obs, sim, epsilon: float | None = None) -> float:
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS:
        return np.nan
    eps = epsilon if epsilon is not None else max(0.01 * float(np.mean(o)), 1e-6)
    return nse(_safe_log(o, eps), _safe_log(s, eps))


def pbias(obs, sim) -> float:
    """Percent bias [%]. Positive = simulation too high."""
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS or o.sum() == 0:
        return np.nan
    return float(100.0 * (s.sum() - o.sum()) / o.sum())


def rmse(obs, sim) -> float:
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS:
        return np.nan
    return float(np.sqrt(np.mean((o - s) ** 2)))


def pearson_r(obs, sim) -> float:
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS or o.std() == 0 or s.std() == 0:
        return np.nan
    return float(np.corrcoef(o, s)[0, 1])


# ---------------------------------------------------------------------------
# remote-sensing / log-normal metrics (Pahlevan et al. 2022)
# ---------------------------------------------------------------------------


def median_symmetric_accuracy(obs, sim) -> float:
    """Median symmetric accuracy epsilon [%].

        eps = 100 * ( exp( median| ln(sim/obs) | ) - 1 )

    The paper's Figs. 6 and 9 report this as ``e``. It is the right choice for
    SSC because the errors are multiplicative and the distribution spans orders
    of magnitude -- an RMSE would be dominated entirely by the few highest
    concentrations.

    Only strictly positive pairs contribute.
    """
    o, s = _align(obs, sim)
    valid = (o > 0) & (s > 0)
    if valid.sum() < MIN_PAIRS:
        return np.nan
    return float(100.0 * (np.exp(np.median(np.abs(np.log(s[valid] / o[valid])))) - 1.0))


def symmetric_signed_bias(obs, sim) -> float:
    """Symmetric signed bias beta [%] (the paper's ``B``).

        Z = median( ln(sim/obs) )
        beta = 100 * sign(Z) * ( exp(|Z|) - 1 )
    """
    o, s = _align(obs, sim)
    valid = (o > 0) & (s > 0)
    if valid.sum() < MIN_PAIRS:
        return np.nan
    z = float(np.median(np.log(s[valid] / o[valid])))
    return float(100.0 * np.sign(z) * (np.exp(abs(z)) - 1.0))


def mape(obs, sim) -> float:
    """Mean absolute percentage error [%]."""
    o, s = _align(obs, sim)
    valid = o != 0
    if valid.sum() < MIN_PAIRS:
        return np.nan
    return float(100.0 * np.mean(np.abs((s[valid] - o[valid]) / o[valid])))


# ---------------------------------------------------------------------------
# peak-oriented metrics -- the paper's central concern
# ---------------------------------------------------------------------------


def peak_kge(obs, sim, quantile: float = 0.95) -> float:
    """KGE restricted to observations above a quantile.

    The whole calibration strategy of the paper is "represent the extremes
    without wrecking the mean", so the extremes need their own score. Computed
    on the *observed* quantile so the subset does not move as parameters change.
    """
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS:
        return np.nan
    threshold = float(np.quantile(o, quantile))
    mask = o >= threshold
    if mask.sum() < MIN_PAIRS:
        return np.nan
    return kge(o[mask], s[mask])


def peak_ratio(obs, sim) -> float:
    """Ratio of simulated to observed maximum. 1 = perfect peak magnitude."""
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS or o.max() == 0:
        return np.nan
    return float(s.max() / o.max())


def peak_timing_error_days(obs, sim) -> float:
    """Signed lag of the simulated peak, in days. Requires pandas input.

    The paper found a 2-3 day offset between the simulated discharge peak and
    the observed water-level peak in the Guaiba, and flagged it as a limitation
    that propagates into the sediment hysteresis. Measure it, do not eyeball it.
    """
    if not (isinstance(obs, pd.Series) and isinstance(sim, pd.Series)):
        raise TypeError("peak_timing_error_days needs pandas Series with DatetimeIndex")
    o = obs.dropna()
    s = sim.dropna()
    if o.empty or s.empty:
        return np.nan
    return float((s.idxmax() - o.idxmax()).total_seconds() / 86400.0)


def volume_error(obs, sim) -> float:
    """Relative error of the total load/volume over the common period [-]."""
    o, s = _align(obs, sim)
    if o.size < MIN_PAIRS or o.sum() == 0:
        return np.nan
    return float((s.sum() - o.sum()) / o.sum())


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

ALL_METRICS = {
    "kge": kge,
    "kge_log": kge_log,
    "nse": nse,
    "log_nse": log_nse,
    "pbias_pct": pbias,
    "rmse": rmse,
    "r": pearson_r,
    "eps_pct": median_symmetric_accuracy,
    "beta_pct": symmetric_signed_bias,
    "mape_pct": mape,
    "peak_kge": peak_kge,
    "peak_ratio": peak_ratio,
    "volume_error": volume_error,
}


def evaluate(obs, sim, metrics: list[str] | None = None) -> dict[str, float]:
    """Compute a dictionary of metrics for one station/variable pair."""
    names = metrics or list(ALL_METRICS)
    out: dict[str, float] = {}
    for name in names:
        fn = ALL_METRICS.get(name)
        if fn is None:
            raise KeyError(f"unknown metric {name!r}; available: {sorted(ALL_METRICS)}")
        out[name] = float(fn(obs, sim))

    o, _ = _align(obs, sim)
    out["n"] = float(o.size)
    if isinstance(obs, pd.Series) and isinstance(sim, pd.Series):
        try:
            out["peak_lag_days"] = peak_timing_error_days(obs, sim)
        except Exception:  # noqa: BLE001 -- a missing DatetimeIndex is not fatal
            out["peak_lag_days"] = np.nan
    return out


def evaluate_many(
    pairs: dict[str, tuple],
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Evaluate several stations at once.

    ``pairs`` maps a label to ``(obs, sim)``. Returns a DataFrame indexed by
    label -- this is what builds the paper's Fig. 7 / Fig. 9 summary tables.
    """
    rows = {label: evaluate(o, s, metrics) for label, (o, s) in pairs.items()}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "station"
    return df


def composite_objective(
    obs,
    sim,
    peak_weight: float = 0.35,
    peak_quantile: float = 0.95,
) -> float:
    """Scalar objective for the calibrator: overall KGE blended with peak KGE.

        J = (1 - w) * KGE + w * KGE_peaks

    Returned as a value to **maximise**. NaN components are treated as the
    worst possible score (-1e6) so a parameter set that produces an unusable
    series is never selected.
    """
    overall = kge(obs, sim)
    peaks = peak_kge(obs, sim, peak_quantile)
    if not np.isfinite(overall):
        return -1e6
    if not np.isfinite(peaks):
        peaks = overall
    w = float(np.clip(peak_weight, 0.0, 1.0))
    return float((1.0 - w) * overall + w * peaks)
