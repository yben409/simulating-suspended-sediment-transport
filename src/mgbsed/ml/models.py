"""Training and honest validation of data-driven SSC / QSS models.

Design choices worth defending in the presentation:

* **Log-target.** SSC spans orders of magnitude and its errors are
  multiplicative, so models are fitted on ``log1p(y)`` and predictions are
  back-transformed. Fitting on the raw scale makes the loss a contest between the
  three largest storms.
* **Blocked CV with a gap.** See :mod:`mgbsed.ml.features`. A random split on this
  data is not a weaker validation, it is a wrong one.
* **A trivial baseline always reported.** A rating-curve model (``SSC = a Q^b``)
  is the benchmark any ML model must beat to have earned its complexity. It very
  often does not, and that is a finding, not a failure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..calibration import metrics as M
from .features import blocked_time_series_split

logger = logging.getLogger("mgbsed.ml.models")


# ---------------------------------------------------------------------------
# baseline
# ---------------------------------------------------------------------------


@dataclass
class RatingCurveModel:
    """``SSC = a * Q^b`` fitted in log space -- the benchmark to beat.

    This is the classical sediment rating curve. It is what a practising
    hydrologist would do with the same data in ten minutes, and reporting it
    alongside every ML result keeps the comparison honest.
    """

    a: float = np.nan
    b: float = np.nan
    q_column: str = "q_m3s"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RatingCurveModel:
        if self.q_column not in X:
            raise KeyError(f"rating curve needs column {self.q_column!r}")
        q = X[self.q_column].to_numpy(dtype=float)
        s = np.asarray(y, dtype=float)
        mask = np.isfinite(q) & np.isfinite(s) & (q > 0) & (s > 0)
        if mask.sum() < 5:
            raise ValueError(f"only {mask.sum()} usable pairs for the rating curve")
        self.b, log_a = np.polyfit(np.log(q[mask]), np.log(s[mask]), 1)
        self.a = float(np.exp(log_a))
        self.b = float(self.b)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        q = np.maximum(X[self.q_column].to_numpy(dtype=float), 0.0)
        return np.where(q > 0, self.a * np.power(q, self.b), 0.0)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


@dataclass
class ModelResult:
    """A trained model plus its validation record."""

    name: str
    model: object
    features: list[str]
    log_target: bool
    fold_metrics: pd.DataFrame
    holdout_metrics: dict[str, float] | None = None
    predictions: pd.Series | None = None
    importances: pd.Series | None = None
    params: dict = field(default_factory=dict)

    def mean_metrics(self) -> pd.Series:
        return self.fold_metrics.mean(numeric_only=True)

    def summary(self) -> str:
        m = self.mean_metrics()
        lines = [
            f"{self.name}: {len(self.features)} features, "
            f"{'log' if self.log_target else 'linear'} target",
            f"  CV (mean over folds): R={m.get('r', np.nan):.3f}  "
            f"KGE={m.get('kge', np.nan):.3f}  "
            f"eps={m.get('eps_pct', np.nan):.1f}%  "
            f"bias={m.get('beta_pct', np.nan):.1f}%",
        ]
        if self.holdout_metrics:
            h = self.holdout_metrics
            lines.append(
                f"  Holdout:  R={h.get('r', np.nan):.3f}  "
                f"KGE={h.get('kge', np.nan):.3f}  "
                f"eps={h.get('eps_pct', np.nan):.1f}%  "
                f"bias={h.get('beta_pct', np.nan):.1f}%  n={int(h.get('n', 0))}"
            )
        if self.importances is not None and len(self.importances):
            top = ", ".join(f"{k} ({v:.3f})" for k, v in self.importances.head(6).items())
            lines.append(f"  top features: {top}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# model factory
# ---------------------------------------------------------------------------


def build_estimator(kind: str, seed: int = 42, **overrides):
    """Instantiate one of the supported regressors.

    ``random_forest`` is the default because it is what the paper used for the
    remote-sensing retrieval, needs almost no tuning, and does not extrapolate --
    a *virtue* here, since an extrapolating model asked about an unprecedented
    flood will happily invent a concentration no river has ever carried.
    """
    if kind == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        params = dict(
            n_estimators=500, max_depth=None, min_samples_leaf=2,
            max_features="sqrt", n_jobs=-1, random_state=seed,
        )
        params.update(overrides)
        return RandomForestRegressor(**params), params

    if kind == "gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor

        params = dict(max_iter=400, learning_rate=0.05, max_depth=None,
                      min_samples_leaf=10, l2_regularization=1.0, random_state=seed)
        params.update(overrides)
        return HistGradientBoostingRegressor(**params), params

    if kind == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:  # pragma: no cover
            raise ImportError("kind='lightgbm' needs lightgbm installed") from exc
        params = dict(n_estimators=600, learning_rate=0.05, num_leaves=31,
                      min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                      reg_lambda=1.0, random_state=seed, n_jobs=-1, verbose=-1)
        params.update(overrides)
        return LGBMRegressor(**params), params

    if kind == "mlp":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        params = dict(hidden_layer_sizes=(64, 32), activation="relu",
                      alpha=1e-3, max_iter=2000, early_stopping=True,
                      random_state=seed)
        params.update(overrides)
        # Scaling is mandatory for an MLP; the tree models do not care.
        return make_pipeline(StandardScaler(), MLPRegressor(**params)), params

    if kind == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), {}

    raise ValueError(
        f"unknown model kind {kind!r}; expected one of random_forest, "
        "gradient_boosting, lightgbm, mlp, ridge"
    )


def _extract_importances(model, features: list[str]) -> pd.Series | None:
    est = model
    if hasattr(est, "steps"):            # sklearn Pipeline
        est = est.steps[-1][1]
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=features).sort_values(ascending=False)
    if hasattr(est, "coef_"):
        return pd.Series(np.abs(np.ravel(est.coef_)), index=features).sort_values(ascending=False)
    return None


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def train_with_cv(
    X: pd.DataFrame,
    y: pd.Series,
    kind: str = "random_forest",
    log_target: bool = True,
    n_splits: int = 5,
    gap_days: int = 30,
    seed: int = 42,
    impute: bool = True,
    **model_kwargs,
) -> ModelResult:
    """Train with blocked time-series CV and refit on the full record.

    Missing features are median-imputed (fitted on the training fold only -- a
    global median would leak test-period information). Tree models can handle
    NaN natively, but imputing keeps every model kind comparable on identical
    inputs.
    """
    if not isinstance(X.index, pd.DatetimeIndex):
        raise TypeError("X must be indexed by date for blocked CV")
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows, y has {len(y)}")

    features = list(X.columns)
    Xv = X.to_numpy(dtype=float)
    yv = np.asarray(y, dtype=float)

    if log_target and np.any(yv < 0):
        raise ValueError("log_target=True but the target contains negative values")

    splits = blocked_time_series_split(X.index, n_splits=n_splits, gap_days=gap_days)
    rows = []
    oof = pd.Series(np.nan, index=X.index, name=f"pred_{kind}")

    for fold, (tr, te) in enumerate(splits):
        Xtr, Xte = Xv[tr].copy(), Xv[te].copy()
        ytr, yte = yv[tr], yv[te]

        if impute:
            med = np.nanmedian(Xtr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(Xtr), Xtr, med)
            Xte = np.where(np.isfinite(Xte), Xte, med)

        est, params = build_estimator(kind, seed=seed, **model_kwargs)
        est.fit(Xtr, np.log1p(ytr) if log_target else ytr)

        pred = est.predict(Xte)
        if log_target:
            pred = np.expm1(pred)
        pred = np.maximum(pred, 0.0)

        oof.iloc[te] = pred
        fold_m = M.evaluate(
            pd.Series(yte, index=X.index[te]), pd.Series(pred, index=X.index[te])
        )
        fold_m["fold"] = fold
        fold_m["n_train"] = len(tr)
        rows.append(fold_m)
        logger.info(
            "  fold %d: n_train=%d n_test=%d  R=%.3f KGE=%.3f",
            fold, len(tr), len(te), fold_m.get("r", np.nan), fold_m.get("kge", np.nan),
        )

    fold_metrics = pd.DataFrame(rows).set_index("fold")

    # Refit on everything for deployment.
    Xall = Xv.copy()
    if impute:
        med = np.nanmedian(Xall, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xall = np.where(np.isfinite(Xall), Xall, med)
    final, params = build_estimator(kind, seed=seed, **model_kwargs)
    final.fit(Xall, np.log1p(yv) if log_target else yv)

    return ModelResult(
        name=kind,
        model=final,
        features=features,
        log_target=log_target,
        fold_metrics=fold_metrics,
        predictions=oof,
        importances=_extract_importances(final, features),
        params=params,
    )


def evaluate_on_holdout(
    result: ModelResult,
    X: pd.DataFrame,
    y: pd.Series,
    impute_from: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Score a trained model on a held-out period.

    ``impute_from`` should be the *training* frame, so imputation values never
    come from the holdout.
    """
    missing = [f for f in result.features if f not in X.columns]
    if missing:
        raise KeyError(f"holdout frame is missing {len(missing)} features, e.g. {missing[:5]}")

    Xv = X[result.features].to_numpy(dtype=float)
    if impute_from is not None:
        med = np.nanmedian(impute_from[result.features].to_numpy(dtype=float), axis=0)
    else:
        med = np.nanmedian(Xv, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xv = np.where(np.isfinite(Xv), Xv, med)

    pred = result.model.predict(Xv)
    if result.log_target:
        pred = np.expm1(pred)
    pred = np.maximum(pred, 0.0)

    m = M.evaluate(pd.Series(np.asarray(y, dtype=float), index=X.index),
                   pd.Series(pred, index=X.index))
    result.holdout_metrics = m
    return m


def compare_models(
    X: pd.DataFrame,
    y: pd.Series,
    kinds: tuple[str, ...] = ("ridge", "random_forest", "gradient_boosting"),
    include_rating_curve: bool = True,
    n_splits: int = 5,
    gap_days: int = 30,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, ModelResult]]:
    """Train several models under identical CV and rank them.

    The rating-curve baseline is included by default and evaluated on the same
    folds. If the tree ensembles do not clearly beat it, say so: with a few
    hundred sparse SSC observations that is the expected outcome, and it is a more
    useful result than a tuned model with a leaked score.
    """
    results: dict[str, ModelResult] = {}
    rows = []

    for kind in kinds:
        logger.info("training %s", kind)
        try:
            res = train_with_cv(X, y, kind=kind, n_splits=n_splits,
                                gap_days=gap_days, seed=seed)
        except Exception as exc:  # noqa: BLE001 -- one bad model must not kill the sweep
            logger.error("%s failed: %s", kind, exc)
            continue
        results[kind] = res
        m = res.mean_metrics()
        rows.append({"model": kind, **{k: float(m.get(k, np.nan))
                                       for k in ("kge", "nse", "r", "eps_pct",
                                                 "beta_pct", "mape_pct", "rmse")}})

    if include_rating_curve and "q_m3s" in X.columns:
        splits = blocked_time_series_split(X.index, n_splits=n_splits, gap_days=gap_days)
        fold_rows = []
        for fold, (tr, te) in enumerate(splits):
            try:
                rc = RatingCurveModel().fit(X.iloc[tr], y.iloc[tr])
                pred = rc.predict(X.iloc[te])
            except ValueError as exc:
                logger.warning("rating curve fold %d skipped: %s", fold, exc)
                continue
            fm = M.evaluate(y.iloc[te], pd.Series(pred, index=X.index[te]))
            fm["fold"] = fold
            fold_rows.append(fm)
        if fold_rows:
            fm_df = pd.DataFrame(fold_rows).set_index("fold")
            mean = fm_df.mean(numeric_only=True)
            rows.append({"model": "rating_curve (baseline)",
                         **{k: float(mean.get(k, np.nan))
                            for k in ("kge", "nse", "r", "eps_pct", "beta_pct",
                                      "mape_pct", "rmse")}})
            results["rating_curve"] = ModelResult(
                name="rating_curve", model=RatingCurveModel().fit(X, y),
                features=["q_m3s"], log_target=False, fold_metrics=fm_df,
            )

    table = pd.DataFrame(rows).set_index("model").sort_values("kge", ascending=False)

    if "rating_curve (baseline)" in table.index and len(table) > 1:
        baseline_kge = table.loc["rating_curve (baseline)", "kge"]
        best = table["kge"].idxmax()
        if best == "rating_curve (baseline)":
            logger.warning(
                "no ML model beat the rating-curve baseline (KGE %.3f). Report this "
                "plainly -- it means the extra features are not carrying signal at "
                "this sample size.", baseline_kge,
            )
    return table, results


def permutation_importance_report(
    result: ModelResult,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Permutation importance -- more trustworthy than tree impurity importance.

    Impurity importance is biased toward high-cardinality features, which here
    means it over-credits the continuous lags over the binary flags. Permutation
    importance on held-out data does not have that bias.
    """
    from sklearn.inspection import permutation_importance

    Xv = X[result.features].to_numpy(dtype=float)
    med = np.nanmedian(Xv, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xv = np.where(np.isfinite(Xv), Xv, med)
    yv = np.log1p(np.asarray(y, dtype=float)) if result.log_target else np.asarray(y, float)

    pi = permutation_importance(
        result.model, Xv, yv, n_repeats=n_repeats, random_state=seed, n_jobs=-1
    )
    return (
        pd.DataFrame({
            "feature": result.features,
            "importance_mean": pi.importances_mean,
            "importance_std": pi.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def save_model(result: ModelResult, path: str) -> str:
    """Persist a trained model with its feature list and metrics."""
    from pathlib import Path

    import joblib

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "name": result.name,
            "model": result.model,
            "features": result.features,
            "log_target": result.log_target,
            "params": result.params,
            "fold_metrics": result.fold_metrics,
            "holdout_metrics": result.holdout_metrics,
        },
        p,
    )
    logger.info("model saved to %s", p)
    return str(p)


def load_model(path: str) -> ModelResult:
    import joblib

    d = joblib.load(path)
    return ModelResult(
        name=d["name"], model=d["model"], features=d["features"],
        log_target=d["log_target"], fold_metrics=d["fold_metrics"],
        holdout_metrics=d.get("holdout_metrics"), params=d.get("params", {}),
    )
