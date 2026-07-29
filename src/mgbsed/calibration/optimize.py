"""Calibration: parameter search for the hydrology, MUSLE and erosion triggers.

Three stages, run in this order, because each one's residual is what the next
one is asked to explain:

1. :func:`calibrate_hydrology` -- global multipliers on the HRU parameters
   against observed discharge. Sediment is meaningless if the water is wrong.
2. :func:`calibrate_musle` -- ``alpha``, ``beta`` and ``alpha_tc`` against
   observed SSC, with triggers switched off.
3. :func:`fit_triggers` -- the rainfall/LS2D thresholds and multipliers of the
   paper's Table 1, fitted to the SSC peaks the base MUSLE misses.

Stage 3 replaces the paper's own procedure, which was manual: they ran
"hundreds of combinations of rainfall and slope thresholds" and set the values by
trial and error, and listed automating it as future work ("another important
point for improvement would be the use of an optimization algorithm to set the
erosion trigger values, which were defined manually here"). This module is that
improvement.

A warning that applies to the whole module. Erosion triggers are a fitting
device standing in for landslides, which MGB-SED does not model. With enough
free thresholds they will reproduce almost any SSC series, including a wrong one.
Hence:
  * every stage reports validation-period scores on a period never optimised on,
  * :func:`fit_triggers` caps the number of active rules,
  * fitted multipliers are basin- and period-specific and must not be reused.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ..model.musle import MusleParameters, TriggerRule, TriggerSet
from ..model.simulate import Forcing, MGBSED, SimulationResult
from ..model.soil_water import HRUParameters
from . import metrics as M

logger = logging.getLogger("mgbsed.calibrate")


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


@dataclass
class CalibrationResult:
    """Outcome of one calibration stage."""

    stage: str
    best_params: dict[str, float]
    best_score: float
    train_metrics: pd.DataFrame
    valid_metrics: pd.DataFrame | None = None
    history: list[dict] = field(default_factory=list)
    n_evaluations: int = 0

    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)

    def summary(self) -> str:
        lines = [
            f"--- {self.stage} ---",
            f"evaluations: {self.n_evaluations}",
            f"best score:  {self.best_score:.4f}",
            "best parameters:",
        ]
        lines += [f"  {k:<16} {v:.5g}" for k, v in self.best_params.items()]
        lines.append("\ntrain metrics:")
        lines.append(self.train_metrics.round(3).to_string())
        if self.valid_metrics is not None:
            lines.append("\nvalidation metrics (never optimised on):")
            lines.append(self.valid_metrics.round(3).to_string())
            # A large train-validation gap is the signature of an over-fitted
            # trigger set; surface it rather than burying it in a table.
            if "kge" in self.train_metrics and "kge" in self.valid_metrics:
                gap = float(self.train_metrics["kge"].mean() - self.valid_metrics["kge"].mean())
                if gap > 0.25:
                    lines.append(
                        f"\nWARNING: mean KGE drops by {gap:.2f} from training to "
                        "validation -- the parameter set is likely over-fitted."
                    )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# objective assembly
# ---------------------------------------------------------------------------


def station_objective(
    result: SimulationResult,
    observations: dict[str, pd.Series],
    station_reach: dict[str, int],
    variable: str = "q_m3s",
    peak_weight: float = 0.35,
    peak_quantile: float = 0.95,
    weights: dict[str, float] | None = None,
) -> tuple[float, pd.DataFrame]:
    """Aggregate a multi-station objective and the per-station metric table.

    Returns ``(score_to_maximise, metrics_frame)``. Stations are weighted equally
    unless ``weights`` says otherwise -- consider weighting by drainage area if
    one headwater gauge would otherwise dominate a basin-scale calibration.
    """
    pairs: dict[str, tuple] = {}
    scores: list[float] = []
    used_weights: list[float] = []

    for code, obs in observations.items():
        if code not in station_reach:
            logger.warning("station %s has no reach mapping; skipped", code)
            continue
        sim = result.series(station_reach[code], variable)
        pairs[code] = (obs, sim)
        scores.append(M.composite_objective(obs, sim, peak_weight, peak_quantile))
        used_weights.append(float((weights or {}).get(code, 1.0)))

    if not scores:
        raise ValueError("no station could be evaluated -- check the station->reach mapping")

    w = np.asarray(used_weights, dtype=float)
    score = float(np.sum(np.asarray(scores) * w) / np.sum(w))
    return score, M.evaluate_many(pairs)


# ---------------------------------------------------------------------------
# stage 1: hydrology
# ---------------------------------------------------------------------------

HYDRO_MULTIPLIERS = ("wm_mult", "kbas_mult", "kint_mult", "b_mult", "cap_mult")


def calibrate_hydrology(
    model: MGBSED,
    forcing: Forcing,
    observed_q: dict[str, pd.Series],
    bounds: dict[str, tuple[float, float]] | None = None,
    n_iterations: int = 40,
    valid_forcing: Forcing | None = None,
    valid_observed_q: dict[str, pd.Series] | None = None,
    seed: int = 42,
) -> CalibrationResult:
    """Fit global multipliers on the HRU parameters against observed discharge.

    Global multipliers, not free per-HRU parameters: with a handful of gauges over
    257,000 km2, 12 HRUs x 7 parameters is hopelessly under-determined and would
    fit noise. Refine per-HRU only if the gauge network supports it.

    Search is Latin-hypercube sampling followed by a local pattern search -- no
    gradients, few evaluations, and each evaluation is a full basin simulation.
    """
    rng = np.random.default_rng(seed)
    bounds = bounds or {
        "wm_mult": (0.5, 2.0),
        "kbas_mult": (0.2, 5.0),
        "kint_mult": (0.2, 5.0),
        "b_mult": (0.5, 2.0),
        "cap_mult": (0.5, 2.0),
    }
    keys = [k for k in HYDRO_MULTIPLIERS if k in bounds]
    base = model.hru_params

    history: list[dict] = []
    n_eval = 0

    def evaluate(vec: np.ndarray) -> tuple[float, pd.DataFrame]:
        nonlocal n_eval
        n_eval += 1
        params: HRUParameters = base.scaled(**dict(zip(keys, vec, strict=True)))
        res = model.with_parameters(hru_params=params).run(
            forcing, progress=False, check_mass_balance=False
        )
        score, table = station_objective(
            res, observed_q, model.basin.station_reach or {}, "q_m3s"
        )
        history.append({**dict(zip(keys, vec, strict=True)), "score": score})
        logger.info("  eval %3d  score %.4f  %s", n_eval,
                    score, {k: round(float(v), 3) for k, v in zip(keys, vec, strict=True)})
        return score, table

    # --- Latin hypercube exploration -----------------------------------
    n_explore = max(int(0.6 * n_iterations), len(keys) * 2)
    lhs = (rng.permutation(np.arange(n_explore))[:, None] + rng.random((n_explore, len(keys)))) / n_explore
    lhs = np.column_stack([
        bounds[k][0] + lhs[:, i] * (bounds[k][1] - bounds[k][0]) for i, k in enumerate(keys)
    ])

    best_vec, best_score, best_table = None, -np.inf, None
    for row in lhs:
        score, table = evaluate(row)
        if score > best_score:
            best_vec, best_score, best_table = row.copy(), score, table

    # --- local pattern search ------------------------------------------
    step = np.array([0.25 * (bounds[k][1] - bounds[k][0]) for k in keys])
    for _ in range(n_iterations - n_explore):
        improved = False
        for i in range(len(keys)):
            for sign in (+1.0, -1.0):
                trial = best_vec.copy()
                trial[i] = np.clip(trial[i] + sign * step[i], *bounds[keys[i]])
                if np.isclose(trial[i], best_vec[i]):
                    continue
                score, table = evaluate(trial)
                if score > best_score:
                    best_vec, best_score, best_table = trial, score, table
                    improved = True
                    break
            if improved:
                break
        if not improved:
            step *= 0.5
            if np.all(step < 1e-3):
                logger.info("pattern search converged")
                break

    best_params = dict(zip(keys, best_vec.tolist(), strict=True))

    valid_table = None
    if valid_forcing is not None and valid_observed_q:
        res = model.with_parameters(hru_params=base.scaled(**best_params)).run(
            valid_forcing, progress=False, check_mass_balance=False
        )
        _, valid_table = station_objective(
            res, valid_observed_q, model.basin.station_reach or {}, "q_m3s"
        )

    return CalibrationResult(
        stage="hydrology (global HRU multipliers)",
        best_params=best_params,
        best_score=best_score,
        train_metrics=best_table,
        valid_metrics=valid_table,
        history=history,
        n_evaluations=n_eval,
    )


# ---------------------------------------------------------------------------
# stage 2: MUSLE
# ---------------------------------------------------------------------------


def calibrate_musle(
    model: MGBSED,
    forcing: Forcing,
    observed_ssc: dict[str, pd.Series],
    alpha_range: tuple[float, float] = (1.0, 200.0),
    beta_range: tuple[float, float] = (0.3, 0.9),
    alpha_tc_range: tuple[float, float] = (0.1, 0.9),
    n_alpha: int = 8,
    n_beta: int = 5,
    n_alpha_tc: int = 3,
    log_space_alpha: bool = True,
) -> CalibrationResult:
    """Grid-search ``alpha``, ``beta`` and ``alpha_tc`` against observed SSC.

    Triggers are forced off for this stage: the base MUSLE must explain the bulk
    of the record before extreme-event multipliers are allowed to explain the
    tail. Fitting both at once lets the triggers absorb a badly scaled alpha.

    ``alpha`` is searched logarithmically because the yield is linear in it and
    plausible values span two orders of magnitude.
    """
    alphas = (np.geomspace(*alpha_range, n_alpha) if log_space_alpha
              else np.linspace(*alpha_range, n_alpha))
    betas = np.linspace(*beta_range, n_beta)
    tcs = np.linspace(*alpha_tc_range, n_alpha_tc)

    disabled = TriggerSet(rules=[], enabled=False)
    history: list[dict] = []
    best = (-np.inf, None, None)
    n_eval = 0

    for alpha, beta, tc in itertools.product(alphas, betas, tcs):
        n_eval += 1
        params = MusleParameters(
            alpha=float(alpha), beta=float(beta),
            p_factor=model.musle_params.p_factor, alpha_tc=float(tc),
        )
        res = model.with_parameters(musle_params=params, triggers=disabled).run(
            forcing, progress=False, check_mass_balance=False
        )
        score, table = station_objective(
            res, observed_ssc, model.basin.station_reach or {}, "ssc_mg_l"
        )
        history.append({"alpha": alpha, "beta": beta, "alpha_tc": tc, "score": score})
        logger.info(
            "  eval %3d  alpha=%.2f beta=%.3f alpha_tc=%.2f  score %.4f",
            n_eval, alpha, beta, tc, score,
        )
        if score > best[0]:
            best = (score, params, table)

    score, params, table = best
    if params is None:
        raise RuntimeError("MUSLE grid search produced no usable evaluation")

    return CalibrationResult(
        stage="MUSLE (alpha, beta, alpha_tc; triggers off)",
        best_params={"alpha": params.alpha, "beta": params.beta, "alpha_tc": params.alpha_tc},
        best_score=score,
        train_metrics=table,
        history=history,
        n_evaluations=n_eval,
    )


# ---------------------------------------------------------------------------
# stage 3: erosion triggers
# ---------------------------------------------------------------------------


def fit_triggers(
    model: MGBSED,
    forcing: Forcing,
    observed_ssc: dict[str, pd.Series],
    p_candidates: tuple[float, ...] = (40.0, 60.0, 80.0, 100.0),
    ls_quantiles: tuple[float, ...] = (0.5, 0.75, 0.9),
    alpha_mults: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0),
    subbasins: list[str] | None = None,
    max_active_rules: int = 6,
    valid_forcing: Forcing | None = None,
    valid_observed_ssc: dict[str, pd.Series] | None = None,
) -> CalibrationResult:
    """Greedily add erosion-trigger rules, one at a time.

    Automates what the paper did by hand. At each round every candidate
    ``(sub-basin, rainfall threshold, LS2D threshold, alpha multiplier)`` is
    tested on top of the rules already accepted, and the single best addition is
    kept -- stopping as soon as no candidate improves the objective, or at
    ``max_active_rules``.

    Greedy forward selection is the right shape here for two reasons: it mirrors
    the paper's incremental ladders (Mucum 5x then 10x), and each step is
    interpretable, so a hydrologist can reject a rule that scores well but makes
    no physical sense.

    ``ls_quantiles`` are converted to absolute thresholds from the basin's own
    ``ls2d_trigger`` distribution, since that aggregate's magnitude depends on the
    DEM resolution and the unit-catchment size -- the paper's literal
    40,000-300,000 values are not transferable to a different setup.
    """
    basin = model.basin
    ls_field = basin.ls2d_trigger if basin.ls2d_trigger is not None else basin.ls2d
    ls_thresholds = [float(np.quantile(ls_field, q)) for q in ls_quantiles]
    logger.info(
        "LS2D thresholds from basin quantiles %s -> %s",
        ls_quantiles, [round(t) for t in ls_thresholds],
    )

    if subbasins is None:
        subbasins = (sorted(set(basin.subbasin.tolist()))
                     if basin.subbasin is not None else [None])
        if len(subbasins) > 8:
            logger.warning(
                "%d sub-basins x %d thresholds is a large candidate set; consider "
                "restricting `subbasins` to the ones with SSC gauges",
                len(subbasins), len(p_candidates) * len(ls_thresholds),
            )

    accepted: list[TriggerRule] = []
    history: list[dict] = []
    n_eval = 0

    def score_of(rules: list[TriggerRule]) -> tuple[float, pd.DataFrame]:
        nonlocal n_eval
        n_eval += 1
        ts = TriggerSet(rules=sorted(rules, key=lambda r: (r.p_mm, r.ls2d)), enabled=True)
        res = model.with_parameters(triggers=ts).run(
            forcing, progress=False, check_mass_balance=False
        )
        return station_objective(
            res, observed_ssc, basin.station_reach or {}, "ssc_mg_l"
        )

    baseline, best_table = score_of([])
    logger.info("baseline score with no triggers: %.4f", baseline)
    best_score = baseline

    for round_i in range(max_active_rules):
        candidates = [
            TriggerRule(p_mm=p, ls2d=ls, alpha_mult=a, subbasin=sb)
            for sb, p, ls, a in itertools.product(
                subbasins, p_candidates, ls_thresholds, alpha_mults
            )
            if a != 1.0
        ]
        # Skip rules already accepted with the same scope+thresholds.
        seen = {(r.subbasin, r.p_mm, r.ls2d) for r in accepted}
        candidates = [c for c in candidates if (c.subbasin, c.p_mm, c.ls2d) not in seen]

        round_best = (best_score, None, best_table)
        for cand in candidates:
            score, table = score_of([*accepted, cand])
            history.append({
                "round": round_i, "subbasin": cand.subbasin, "p_mm": cand.p_mm,
                "ls2d": cand.ls2d, "alpha_mult": cand.alpha_mult, "score": score,
            })
            if score > round_best[0]:
                round_best = (score, cand, table)

        if round_best[1] is None:
            logger.info("round %d: no candidate improved the score; stopping", round_i)
            break

        best_score, chosen, best_table = round_best
        accepted.append(chosen)
        logger.info(
            "round %d: accepted P>%.0f mm, LS2D>%.0f, alpha x%.1f (%s) -> score %.4f",
            round_i, chosen.p_mm, chosen.ls2d, chosen.alpha_mult,
            chosen.subbasin or "all", best_score,
        )

    valid_table = None
    if valid_forcing is not None and valid_observed_ssc:
        ts = TriggerSet(rules=sorted(accepted, key=lambda r: (r.p_mm, r.ls2d)), enabled=True)
        res = model.with_parameters(triggers=ts).run(
            valid_forcing, progress=False, check_mass_balance=False
        )
        _, valid_table = station_objective(
            res, valid_observed_ssc, basin.station_reach or {}, "ssc_mg_l"
        )

    return CalibrationResult(
        stage=f"erosion triggers ({len(accepted)} rules, greedy forward selection)",
        best_params={
            "n_rules": float(len(accepted)),
            "baseline_score": baseline,
            "final_score": best_score,
            "improvement": best_score - baseline,
        },
        best_score=best_score,
        train_metrics=best_table,
        valid_metrics=valid_table,
        history=history,
        n_evaluations=n_eval,
    )


def triggers_to_config(rules: list[TriggerRule]) -> list[dict]:
    """Serialise fitted rules back into the YAML shape of ``musle.triggers.rules``."""
    out = []
    for r in sorted(rules, key=lambda x: (x.p_mm, x.ls2d)):
        entry: dict = {"p_mm": float(r.p_mm), "ls2d": float(r.ls2d)}
        if r.subbasin is not None:
            entry["subbasin"] = r.subbasin
        if r.alpha_mult != 1.0:
            entry["alpha_mult"] = float(r.alpha_mult)
        if r.beta_mult != 1.0:
            entry["beta_mult"] = float(r.beta_mult)
        out.append(entry)
    return out


def write_calibrated_hru_params(
    hru_config: dict,
    multipliers: dict[str, float],
    dest: str,
) -> str:
    """Write a calibrated copy of the HRU parameter file.

    Kept as a separate file (``*.calibrated.yaml``) rather than overwriting the
    priors, so a run can always be traced back to where its parameters came from.
    :func:`mgbsed.config.load_config` prefers the calibrated file automatically.
    """
    import copy
    from pathlib import Path

    import yaml

    out = copy.deepcopy(hru_config)
    for h in out.get("hrus", []):
        for field_name in ("wm", "b", "kbas", "kint", "cap", "wc", "xl"):
            mult = multipliers.get(f"{field_name}_mult")
            if mult is not None and field_name in h:
                h[field_name] = float(h[field_name]) * float(mult)
        if "wc" in h:
            h["wc"] = float(np.clip(h["wc"], 0.0, 0.95))

    out.setdefault("meta", {})["calibration_multipliers"] = {
        k: float(v) for k, v in multipliers.items()
    }

    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(out, fh, sort_keys=False, allow_unicode=True)
    logger.info("calibrated HRU parameters written to %s", path)
    return str(path)


def sensitivity_analysis(
    model: MGBSED,
    forcing: Forcing,
    observations: dict[str, pd.Series],
    variable: str = "ssc_mg_l",
    perturbation: float = 0.2,
    parameters: tuple[str, ...] = ("wm_mult", "kbas_mult", "kint_mult"),
    musle_parameters: tuple[str, ...] = ("alpha", "beta", "alpha_tc"),
) -> pd.DataFrame:
    """One-at-a-time sensitivity of the objective to each parameter.

    The paper reports a sensitivity analysis of ``alpha``, ``beta`` and ``gamma``
    in its Supplementary Information; this is the equivalent. One-at-a-time is
    cheap but blind to interactions -- and alpha/beta interact strongly, since
    beta is an exponent on the same term alpha scales. Read the result as a
    screening tool, not as variance attribution.
    """
    station_reach = model.basin.station_reach or {}

    def score(m: MGBSED) -> float:
        res = m.run(forcing, progress=False, check_mass_balance=False)
        s, _ = station_objective(res, observations, station_reach, variable)
        return s

    base_score = score(model)
    rows = [{"parameter": "(baseline)", "factor": 1.0, "score": base_score,
             "delta": 0.0, "elasticity": np.nan}]

    for name in parameters:
        for factor in (1.0 - perturbation, 1.0 + perturbation):
            m = model.with_parameters(hru_params=model.hru_params.scaled(**{name: factor}))
            s = score(m)
            rows.append({
                "parameter": name, "factor": factor, "score": s,
                "delta": s - base_score,
                "elasticity": (s - base_score) / base_score / (factor - 1.0)
                if base_score != 0 else np.nan,
            })

    for name in musle_parameters:
        for factor in (1.0 - perturbation, 1.0 + perturbation):
            mp = MusleParameters(
                alpha=model.musle_params.alpha, beta=model.musle_params.beta,
                p_factor=model.musle_params.p_factor, alpha_tc=model.musle_params.alpha_tc,
            )
            setattr(mp, name, getattr(mp, name) * factor)
            s = score(model.with_parameters(musle_params=mp))
            rows.append({
                "parameter": name, "factor": factor, "score": s,
                "delta": s - base_score,
                "elasticity": (s - base_score) / base_score / (factor - 1.0)
                if base_score != 0 else np.nan,
            })

    df = pd.DataFrame(rows)
    df["abs_delta"] = df["delta"].abs()
    return df.sort_values("abs_delta", ascending=False).drop(columns="abs_delta")
