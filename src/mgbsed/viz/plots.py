"""Figures reproducing the paper's plots.

    Fig. 7  :func:`plot_calibration_scatter`  observed vs simulated SSC
    Fig. 8  :func:`plot_discharge`            simulated Q with observed peaks marked
    Fig. 9  :func:`plot_rs_comparison`        model vs remote-sensing SSC, log-log
    Fig. 11 :func:`plot_qss_series`           QSS time series, annotated peaks
    --      :func:`plot_hysteresis`           Q-SSC loops per event
    --      :func:`plot_event_comparison`     event totals side by side

All functions take an explicit ``ax`` where sensible so panels can be composed,
and return the Figure. Nothing is shown; callers save.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("mgbsed.viz")

# Palette chosen to stay legible in greyscale and for the common colour-vision
# deficiencies -- these figures end up in printed reports and slides.
SIM_COLOUR = "#0F62FE"
OBS_COLOUR = "#161616"
SED_COLOUR = "#D4661A"
EVENT_COLOURS = ["#0F62FE", "#D4661A", "#198038", "#8A3FFC", "#DA1E28"]
GRID_KW = dict(alpha=0.25, linewidth=0.6)


def _style(ax) -> None:
    ax.grid(True, **GRID_KW)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _new_axes(ax, figsize):
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    return ax.figure, ax


# ---------------------------------------------------------------------------
# time series
# ---------------------------------------------------------------------------


def plot_discharge(
    simulated: pd.Series,
    observed_peaks: pd.Series | None = None,
    title: str = "Simulated water discharge",
    ax=None,
):
    """The paper's Fig. 8: simulated Q with observed peak days marked.

    ``observed_peaks`` is a sparse Series of observed values at their dates -- the
    paper only had the water-level peak dates at Cais Maua, not a full series, and
    the resulting 2-3 day offset was one of its stated limitations.
    """
    fig, ax = _new_axes(ax, (11, 4))
    ax.plot(simulated.index, simulated.to_numpy(), color=SIM_COLOUR, lw=1.2,
            label="simulated")

    if observed_peaks is not None and len(observed_peaks.dropna()):
        obs = observed_peaks.dropna()
        ax.scatter(obs.index, obs.to_numpy(), color=OBS_COLOUR, s=42, zorder=5,
                   label="observed peak day")
        for t, v in obs.items():
            ax.annotate(f"{pd.Timestamp(t):%d %b %Y}\n{v:,.0f}",
                        xy=(t, v), xytext=(6, 10), textcoords="offset points",
                        fontsize=7.5, style="italic", color=OBS_COLOUR)

    ax.set_ylabel("Q (m³/s)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_qss_series(
    series: dict[str, pd.Series],
    events: list | None = None,
    annotate_peaks: bool = True,
    title: str = "Suspended sediment discharge",
):
    """The paper's Fig. 11: one stacked panel per site, peaks annotated.

    ``series`` maps a site label to a QSS Series in t/day; plotted in kt/day, as
    in the paper. Event windows are shaded so the reader can see which peak
    belongs to which event.
    """
    import matplotlib.pyplot as plt

    n = len(series)
    if n == 0:
        raise ValueError("no series to plot")

    fig, axes = plt.subplots(n, 1, figsize=(11, 2.9 * n), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, (label, s) in zip(axes, series.items(), strict=True):
        kt = s.to_numpy(dtype=float) / 1000.0
        ax.plot(s.index, kt, color=SED_COLOUR, lw=1.2)
        ax.fill_between(s.index, 0, kt, color=SED_COLOUR, alpha=0.15)
        ax.set_ylabel("QSS (kt/day)")
        ax.text(0.012, 0.88, label, transform=ax.transAxes, fontsize=11,
                fontweight="bold", color=SED_COLOUR)
        _style(ax)

        if events:
            for colour, ev in zip(EVENT_COLOURS, events, strict=False):
                ax.axvspan(ev.start, ev.end, color=colour, alpha=0.07)

        if annotate_peaks and events:
            for ev in events:
                window = s.loc[ev.start : ev.end]
                if window.empty:
                    continue
                t_peak = window.idxmax()
                v_peak = float(window.max()) / 1000.0
                ax.annotate(f"{pd.Timestamp(t_peak):%d %b %Y}\n{v_peak:,.0f} kt/day",
                            xy=(t_peak, v_peak), xytext=(0, 8),
                            textcoords="offset points", fontsize=7.5,
                            style="italic", ha="center", color=SED_COLOUR)

    axes[0].set_title(title)
    axes[-1].set_xlabel("")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# scatter comparisons
# ---------------------------------------------------------------------------


def plot_calibration_scatter(
    pairs: dict[str, tuple[pd.Series, pd.Series]],
    metric_label: str = "KGE",
    ncols: int = 2,
):
    """The paper's Fig. 7: simulated vs observed SSC per calibration station.

    Plotted as time series with observations overlaid as points, matching the
    paper -- a scatter alone hides the timing errors that dominate daily SSC
    comparison.
    """
    import matplotlib.pyplot as plt

    from ..calibration.metrics import kge

    n = len(pairs)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 3.1 * nrows),
                             squeeze=False)
    flat = axes.ravel()

    for ax, (label, (obs, sim)) in zip(flat, pairs.items(), strict=False):
        ax.plot(sim.index, sim.to_numpy(), color=OBS_COLOUR, lw=0.9, label="Sim")
        o = obs.dropna()
        ax.scatter(o.index, o.to_numpy(), s=16, color=SIM_COLOUR, zorder=5, label="Obs")
        score = kge(obs, sim)
        ax.set_title(f"{label} -- {metric_label} = {score:.2f}", fontsize=10)
        ax.set_ylabel("SSC (mg/L)")
        ax.legend(frameon=False, fontsize=8)
        _style(ax)

    for ax in flat[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_rs_comparison(
    model_ssc: np.ndarray,
    rs_ssc: np.ndarray,
    label: str = "",
    ax=None,
):
    """The paper's Fig. 9: model vs remote-sensing SSC on log-log axes.

    Annotated with the same statistics the paper reports (epsilon, beta, MAPE, R,
    N) so the panels are directly comparable to theirs.
    """
    from ..calibration.metrics import (
        mape,
        median_symmetric_accuracy,
        pearson_r,
        symmetric_signed_bias,
    )

    fig, ax = _new_axes(ax, (4.6, 4.6))

    x = np.asarray(rs_ssc, dtype=float)
    y = np.asarray(model_ssc, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[ok], y[ok]

    ax.scatter(x, y, s=22, facecolor="#E8503A", edgecolor="#8C2D1E",
               linewidth=0.4, alpha=0.75)

    if x.size:
        lo = max(min(x.min(), y.min()) * 0.7, 1e-2)
        hi = max(x.max(), y.max()) * 1.4
        ax.plot([lo, hi], [lo, hi], color="#555555", lw=0.9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Remote sensing SSC (mg/L)")
    ax.set_ylabel("MGB-SED SSC (mg/L)")

    stats = "\n".join([
        f"ε = {median_symmetric_accuracy(x, y):.2f}%",
        f"β = {symmetric_signed_bias(x, y):.2f}%",
        f"MAPE = {mape(x, y):.2f}%",
        f"R = {pearson_r(x, y):.2f}",
        f"N = {x.size}",
    ])
    ax.text(0.04, 0.96, stats, transform=ax.transAxes, va="top", fontsize=8.5,
            family="monospace")
    if label:
        ax.set_title(label, fontsize=10)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_hysteresis(
    q: pd.Series,
    ssc: pd.Series,
    events: list,
    ncols: int = 3,
):
    """Q-SSC loops per event, with the arrow of time.

    The direction of travel is the whole point, so points are coloured by day and
    arrows are drawn along the path -- a plain scatter cannot show whether a loop
    is clockwise.
    """
    import matplotlib.pyplot as plt

    n = len(events)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.7 * nrows),
                             squeeze=False)
    flat = axes.ravel()

    for ax, ev in zip(flat, events, strict=False):
        qq = q.loc[ev.start : ev.end].to_numpy(dtype=float)
        ss = ssc.loc[ev.start : ev.end].to_numpy(dtype=float)
        if qq.size < 3:
            ax.set_visible(False)
            continue

        days = np.arange(qq.size)
        ax.plot(qq, ss, color="#999999", lw=0.8, zorder=1)
        sc = ax.scatter(qq, ss, c=days, cmap="viridis", s=26, zorder=3)

        step = max(qq.size // 8, 1)
        for i in range(0, qq.size - step, step):
            ax.annotate("", xy=(qq[i + step], ss[i + step]), xytext=(qq[i], ss[i]),
                        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9))

        ax.set_xlabel("Q (m³/s)")
        ax.set_ylabel("SSC (mg/L)")
        ax.set_title(ev.label if hasattr(ev, "label") else str(ev), fontsize=9)
        _style(ax)
        fig.colorbar(sc, ax=ax, label="day of event", pad=0.02)

    for ax in flat[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_event_comparison(totals: pd.DataFrame, ax=None):
    """Bar chart of total load and peak QSS per event."""
    fig, ax = _new_axes(ax, (8.5, 4.0))

    labels = totals["event_label"].tolist()
    y = np.arange(len(labels))
    ax.barh(y, totals["total_load_Mt"].to_numpy(), color=SED_COLOUR, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Total suspended load (Mt)")

    for i, (total, peak) in enumerate(
        zip(totals["total_load_Mt"], totals["peak_qss_kt_day"], strict=True)
    ):
        ax.text(total, i, f"  {total:,.1f} Mt   (peak {peak:,.0f} kt/day)",
                va="center", fontsize=8)

    ax.set_xlim(0, totals["total_load_Mt"].max() * 1.55)
    _style(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# demo composite
# ---------------------------------------------------------------------------


def demo_figure(result, basin, events, dest_dir: str | Path) -> Path:
    """Four-panel overview written by ``scripts/99_demo_synthetic.py``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    code = next(iter(basin.station_reach or {"": 0}))
    q = result.at_station(basin, code, "q_m3s")
    ssc = result.at_station(basin, code, "ssc_mg_l")
    qss = result.at_station(basin, code, "qss_t_day")
    flooded = result.at_station(basin, code, "flooded_area_km2")

    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)

    axes[0].plot(q.index, q.to_numpy(), color=SIM_COLOUR, lw=1.1)
    axes[0].set_ylabel("Q (m³/s)")
    axes[0].set_title(f"Synthetic demo -- station {code} (fictional values)")

    axes[1].plot(ssc.index, ssc.to_numpy(), color=SED_COLOUR, lw=1.1)
    axes[1].set_ylabel("SSC (mg/L)")

    axes[2].plot(qss.index, qss.to_numpy() / 1000.0, color=SED_COLOUR, lw=1.1)
    axes[2].fill_between(qss.index, 0, qss.to_numpy() / 1000.0,
                         color=SED_COLOUR, alpha=0.15)
    axes[2].set_ylabel("QSS (kt/day)")

    axes[3].plot(flooded.index, flooded.to_numpy(), color="#198038", lw=1.1)
    axes[3].set_ylabel("flooded area (km²)")

    for ax in axes:
        _style(ax)
        for colour, ev in zip(EVENT_COLOURS, events, strict=False):
            ax.axvspan(ev.start, ev.end, color=colour, alpha=0.07)

    fig.tight_layout()
    path = dest_dir / "demo_synthetic_overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save(fig, path: str | Path, dpi: int = 200) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    logger.info("figure written to %s", p)
    return p
