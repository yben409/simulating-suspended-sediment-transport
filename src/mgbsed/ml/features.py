"""Feature engineering for data-driven SSC / QSS models.

The physical model gives a mechanistic estimate; the ML layer serves two
different purposes on top of it, and it is worth being explicit about which one
you are doing:

1. **Residual correction / emulation.** Learn what MGB-SED systematically gets
   wrong (e.g. the 2-3 day peak-timing offset the paper reports) and correct it.
2. **Independent benchmark.** Predict SSC directly from forcing and discharge, so
   the physical model's skill can be judged against a purely statistical
   competitor trained on the same data.

The features below are built to encode the sediment-transport physics a tree
ensemble cannot discover on its own from a short record: antecedent wetness,
hysteresis direction, rate of change, and seasonality.

Non-negotiable rule for this dataset
------------------------------------
**Never random-split a hydrological time series.** Adjacent days are strongly
autocorrelated, so a random split leaks the answer and inflates every score --
often from a real R^2 of 0.4 to an apparent 0.9. Use
:func:`blocked_time_series_split`, and if you take one thing from this module,
take that.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("mgbsed.ml.features")


# ---------------------------------------------------------------------------
# individual feature families
# ---------------------------------------------------------------------------


def add_lags(
    df: pd.DataFrame, columns: list[str], lags: list[int], prefix: str = ""
) -> pd.DataFrame:
    """Add lagged copies of ``columns``.

    Lags are the mechanism by which a tabular model represents travel time. For
    the Magdalena main stem, a pulse takes days to reach Calamar, so lags out to
    14-30 days are physically meaningful, not just noise.
    """
    out = df.copy()
    for col in columns:
        if col not in out:
            logger.warning("cannot lag missing column %r", col)
            continue
        for lag in lags:
            out[f"{prefix}{col}_lag{lag}"] = out[col].shift(lag)
    return out


def add_rolling(
    df: pd.DataFrame,
    columns: list[str],
    windows: list[int],
    stats: tuple[str, ...] = ("mean", "sum", "max"),
) -> pd.DataFrame:
    """Rolling aggregates -- the antecedent-wetness proxies.

    Only trailing windows are used (``closed='left'`` semantics via ``shift(1)``)
    so no feature can see the day it is predicting. Forgetting that shift is the
    second most common leak after random splitting.
    """
    out = df.copy()
    for col in columns:
        if col not in out:
            continue
        shifted = out[col].shift(1)
        for w in windows:
            roll = shifted.rolling(w, min_periods=max(1, w // 3))
            for stat in stats:
                out[f"{col}_roll{w}_{stat}"] = getattr(roll, stat)()
    return out


def add_rate_of_change(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """First differences and normalised rates.

    ``dq_dt`` is the single most important non-linear feature for SSC: at equal
    discharge, a rising limb carries far more sediment than a falling one. Without
    it, a model cannot express hysteresis at all.
    """
    out = df.copy()
    for col in columns:
        if col not in out:
            continue
        d = out[col].diff()
        out[f"d{col}_dt"] = d
        out[f"d{col}_dt_norm"] = d / out[col].shift(1).replace(0, np.nan)
        out[f"{col}_rising"] = (d > 0).astype(float)
    return out


def add_hysteresis_index(
    df: pd.DataFrame, q_col: str = "q_m3s", window: int = 15
) -> pd.DataFrame:
    """A rolling proxy for the hysteresis loop direction and strength.

    The paper identifies three loop types at the Guaiba entrance -- clockwise
    (Sep 2023), counter-clockwise (Nov 2023) and figure-eight (May 2024) -- and
    attributes them to which tributary peaks first. This index encodes the local
    version of that signal:

        position within the recent flow range, and whether the flow is on the
        rising or falling side of the window's peak.

    A positive ``hysteresis_index`` means "high flow, and the peak is behind us"
    (falling limb); negative means rising limb.
    """
    out = df.copy()
    if q_col not in out:
        logger.warning("hysteresis index needs %r; skipped", q_col)
        return out

    q = out[q_col]
    roll_min = q.rolling(window, min_periods=3).min()
    roll_max = q.rolling(window, min_periods=3).max()
    span = (roll_max - roll_min).replace(0, np.nan)

    position = (q - roll_min) / span
    # Index of the window maximum, relative to the current day.
    argmax_offset = q.rolling(window, min_periods=3).apply(
        lambda x: float(len(x) - 1 - np.argmax(x)), raw=True
    )
    falling = (argmax_offset > 0).astype(float) * 2.0 - 1.0

    out["flow_position"] = position
    out["hysteresis_index"] = position * falling
    out["days_since_peak"] = argmax_offset
    return out


def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclic day-of-year encoding.

    The Magdalena is bimodal (two wet seasons: roughly April-May and
    October-November), so a single sine/cosine pair is not enough -- the second
    harmonic is what lets the model represent two peaks per year.
    """
    out = df.copy()
    doy = out.index.dayofyear.to_numpy(dtype=float)
    for k in (1, 2):
        out[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        out[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    out["month"] = out.index.month
    return out


def add_upstream_features(
    df: pd.DataFrame,
    upstream: dict[str, pd.Series],
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """Bring in simulated series from upstream reaches, optionally lagged.

    This is how the ML model gets access to the routing structure -- for a gauge
    at Calamar, the QSS simulated at the Cauca and Middle Magdalena confluences,
    lagged by their travel times, carries most of the signal.
    """
    out = df.copy()
    for name, series in upstream.items():
        aligned = series.reindex(out.index)
        out[f"up_{name}"] = aligned
        for lag in (lags or []):
            out[f"up_{name}_lag{lag}"] = aligned.shift(lag)
    return out


def add_static_features(df: pd.DataFrame, statics: dict[str, float]) -> pd.DataFrame:
    """Broadcast catchment descriptors (mean LS2D, area, forest fraction ...).

    Constant per station, so they are only useful when several stations are
    pooled into one model. In a single-station model they are pure noise and a
    tree will happily split on them -- drop them there.
    """
    out = df.copy()
    for k, v in statics.items():
        out[k] = float(v)
    return out


def add_landslide_proxy(
    df: pd.DataFrame,
    precip_col: str = "precip_mm",
    intensity_window: int = 3,
    antecedent_window: int = 15,
    intensity_threshold: float = 60.0,
    antecedent_threshold: float = 150.0,
) -> pd.DataFrame:
    """A rainfall-based mass-movement susceptibility proxy.

    Landslides are the process MGB-SED cannot represent, and the erosion triggers
    are only a crude stand-in. Empirical landslide thresholds are typically stated
    as a combination of short-duration intensity and antecedent wetness, which is
    what this encodes.

    ``landslide_proxy`` is the product of the two normalised excesses, so it fires
    only when a burst lands on already-wet ground -- the condition behind the
    19 April 2017 Manizales debris flows. Thresholds are indicative and should be
    refitted against a Colombian landslide inventory (e.g. SIMMA/SGC) before the
    feature is trusted.
    """
    out = df.copy()
    if precip_col not in out:
        logger.warning("landslide proxy needs %r; skipped", precip_col)
        return out

    p = out[precip_col]
    intensity = p.rolling(intensity_window, min_periods=1).sum()
    antecedent = p.shift(intensity_window).rolling(antecedent_window, min_periods=1).sum()

    i_excess = np.clip(intensity / intensity_threshold - 1.0, 0.0, None)
    a_excess = np.clip(antecedent / antecedent_threshold - 1.0, 0.0, None)

    out["rain_intensity_3d"] = intensity
    out["rain_antecedent_15d"] = antecedent
    out["landslide_proxy"] = i_excess * a_excess
    out["landslide_flag"] = ((i_excess > 0) & (a_excess > 0)).astype(float)
    return out


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------


def build_feature_table(
    target: pd.Series,
    forcing: pd.DataFrame,
    simulated: pd.DataFrame | None = None,
    upstream: dict[str, pd.Series] | None = None,
    statics: dict[str, float] | None = None,
    lags: list[int] | None = None,
    windows: list[int] | None = None,
    enso: pd.Series | None = None,
    drop_na_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Assemble the full design matrix for one station.

    Parameters
    ----------
    target
        Observed SSC [mg/L] or QSS [t/day], daily, with gaps.
    forcing
        Daily catchment-average forcing; at minimum ``precip_mm``.
    simulated
        MGB-SED output at the station: ``q_m3s``, ``ssc_mg_l``, ``qss_t_day``...
        Including these makes the model a *correction* to the physics rather than
        a replacement, which is usually the more defensible framing.
    enso
        Monthly Nino 3.4 anomaly; resampled to daily and forward-filled.

    Returns
    -------
    ``(X, y)`` aligned and NaN-free in ``y``. Rows where *all* features are NaN
    (the warm-up window consumed by the longest lag) are dropped.
    """
    lags = lags or [1, 2, 3, 5, 7, 14, 30]
    windows = windows or [3, 7, 15, 30, 90]

    df = forcing.copy()
    if simulated is not None:
        df = df.join(simulated, how="outer", rsuffix="_sim")

    if enso is not None:
        df["enso"] = enso.reindex(df.index, method="ffill")

    dynamic = [c for c in ("precip_mm", "q_m3s", "etp_mm", "ssc_mg_l", "qss_t_day")
               if c in df.columns]

    df = add_lags(df, dynamic, lags)
    df = add_rolling(df, dynamic, windows)
    df = add_rate_of_change(df, [c for c in ("q_m3s", "precip_mm") if c in df.columns])
    df = add_hysteresis_index(df)
    df = add_seasonality(df)
    df = add_landslide_proxy(df)

    if upstream:
        df = add_upstream_features(df, upstream, lags=[1, 2, 3, 5])
    if statics:
        df = add_static_features(df, statics)

    y = target.reindex(df.index)
    if drop_na_target:
        keep = y.notna()
        df, y = df.loc[keep], y.loc[keep]

    # Drop the warm-up rows where the long rolling windows are still empty.
    all_nan = df.isna().all(axis=1)
    df, y = df.loc[~all_nan], y.loc[~all_nan]

    # Constant columns carry no information and confuse feature-importance plots.
    nunique = df.nunique(dropna=False)
    constant = nunique[nunique <= 1].index.tolist()
    if constant:
        logger.info("dropping %d constant feature(s): %s", len(constant), constant[:8])
        df = df.drop(columns=constant)

    logger.info("feature table: %d rows x %d features", len(df), df.shape[1])
    if len(df) < 50:
        logger.warning(
            "only %d labelled rows -- far too few to train and honestly validate a "
            "flexible model. Report this as a data limitation rather than a result.",
            len(df),
        )
    return df, y


# ---------------------------------------------------------------------------
# splitting
# ---------------------------------------------------------------------------


def blocked_time_series_split(
    index: pd.DatetimeIndex,
    n_splits: int = 5,
    gap_days: int = 30,
    test_size: float | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window CV with a gap between train and test.

    Yields ``(train_idx, test_idx)`` positional arrays. The ``gap_days`` buffer
    between the end of training and the start of testing is what removes the
    autocorrelation leak that lags and rolling windows would otherwise carry
    across the boundary. With 30-day rolling features, a gap shorter than 30 days
    still leaks.

    Expanding rather than sliding, so every fold trains on all prior data -- which
    matches how the model would actually be used.
    """
    n = len(index)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    test_len = int(test_size * n) if test_size else n // (n_splits + 1)
    if test_len < 1:
        raise ValueError(f"test folds would be empty (n={n}, n_splits={n_splits})")

    # Convert the gap from days to rows using the median spacing, so the function
    # is correct for gappy (irregular) observation series too.
    if n > 1:
        median_step = float(np.median(np.diff(index.values).astype("timedelta64[D]").astype(float)))
        median_step = max(median_step, 1.0)
    else:
        median_step = 1.0
    gap_rows = int(np.ceil(gap_days / median_step))

    splits = []
    for k in range(n_splits):
        test_end = n - (n_splits - 1 - k) * test_len
        test_start = test_end - test_len
        train_end = test_start - gap_rows
        if train_end <= 10:
            logger.warning("fold %d has too little training data; skipped", k)
            continue
        splits.append((np.arange(0, train_end), np.arange(test_start, test_end)))

    if not splits:
        raise ValueError(
            f"no usable folds for n={n}, n_splits={n_splits}, gap_days={gap_days}. "
            "Reduce the gap or the number of splits."
        )
    return splits


def holdout_by_year(
    index: pd.DatetimeIndex, test_years: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Split by calendar year -- the cleanest story for a presentation.

    E.g. train on everything up to 2015, test on 2016-2017. Any skill on a
    held-out year is much harder to argue away than a cross-validated score.
    """
    years = index.year.to_numpy()
    test_mask = np.isin(years, test_years)
    if not test_mask.any():
        raise ValueError(f"no rows in the test years {test_years}")
    if test_mask.all():
        raise ValueError("test years cover the whole record; nothing left to train on")
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
