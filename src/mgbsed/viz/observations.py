"""Exploratory plots of the OBSERVATIONS alone -- no model output involved.

These exist because the model is not calibrated yet, and because two of the
project's central claims can be checked without it:

* whether the monitoring network actually supports the study period (availability)
* whether the ENSO contrast the study is built on is visible in the raw data

If the second figure shows no contrast between the 2010-11 La Nina and the
2015-16 El Nino, the research design is wrong and no amount of calibration fixes
it. Better to find that out from a plot than from a model run.

Palette: the validated categorical default. Slot 1 blue / slot 2 orange for the
two ENSO phases -- that pair clears the all-pairs CVD and normal-vision floors in
both modes (worst ΔE 24.7 protan, 33.6 normal), so the phases stay distinguishable
for colourblind readers and in greyscale print.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("mgbsed.viz.obs")

# Categorical slots, fixed order, never cycled.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"

# Sequential magnitude ramp: ONE hue, light -> dark. Never a rainbow.
SEQ_HUE = "Blues"

INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8983"
SURFACE = "#fcfcfb"
GRID = "#e3e2dd"

# ENSO phases. Oceanic Nino Index thresholds sustained over 5 overlapping
# seasons; dates are the conventional event windows for these two events.
ENSO_EVENTS = {
    "La Nina 2010-12": ("2010-06-01", "2012-04-30"),
    "El Nino 2015-16": ("2015-03-01", "2016-05-31"),
}


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    """Recessive grid and axes; the data carries the ink."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=0.8)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


# ---------------------------------------------------------------------------
# 1. availability
# ---------------------------------------------------------------------------

def plot_availability(sed: pd.DataFrame, dis: pd.DataFrame, dest,
                      years: tuple[int, int] = (2008, 2018)):
    """Station x year record counts, sediment and discharge side by side.

    A heat map rather than a line chart because the question is coverage, not
    trend: the reader needs to see which station-years are usable at a glance.
    Sequential single-hue ramp -- the quantity is magnitude, so a rainbow would
    imply categories that do not exist.
    """
    import matplotlib.pyplot as plt

    def matrix(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["year"] = pd.to_datetime(d["date"]).dt.year
        d = d[d.year.between(*years)]
        m = d.pivot_table(index="station", columns="year", values="value",
                          aggfunc="size", fill_value=0)
        # Order by total coverage so the well-observed stations read first.
        return m.loc[m.sum(axis=1).sort_values(ascending=False).index]

    ms, md = matrix(sed), matrix(dis)
    span = list(range(years[0], years[1] + 1))
    ms = ms.reindex(columns=span, fill_value=0)
    md = md.reindex(columns=span, fill_value=0)

    h = max(4.0, 0.14 * (len(ms) + len(md)))
    fig, axes = plt.subplots(
        2, 1, figsize=(9, h), facecolor=SURFACE,
        gridspec_kw={"height_ratios": [len(ms), len(md)], "hspace": 0.10},
    )

    for ax, m, label in ((axes[0], ms, "Suspended sediment (CM)"),
                         (axes[1], md, "Discharge (Caudal)")):
        # Cap the scale at ~daily so a few sub-daily stations don't flatten
        # everything else into one indistinguishable shade.
        im = ax.imshow(m.values, aspect="auto", cmap=SEQ_HUE,
                       vmin=0, vmax=366, interpolation="nearest")
        ax.set_xticks(range(len(span)))
        ax.set_xticklabels(span if ax is axes[1] else [], fontsize=9, color=INK_2)
        ax.set_yticks([])
        ax.set_ylabel(f"{label}\n{len(m)} stations", color=INK_2, fontsize=9)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)
        cb.set_label("records / year", color=INK_2, fontsize=8)
        cb.ax.tick_params(colors=INK_2, labelsize=8, length=2)
        cb.outline.set_visible(False)

    axes[0].set_title(
        "Observation coverage by station and year\n"
        "each row is one gauge; darker means more records",
        color=INK, fontsize=11, loc="left", pad=10,
    )
    fig.savefig(dest, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    logger.info("wrote %s", dest)
    return ms, md


# ---------------------------------------------------------------------------
# 2. ENSO contrast
# ---------------------------------------------------------------------------

def plot_enso_contrast(sed: pd.DataFrame, dis: pd.DataFrame, dest,
                       min_days: int = 60):
    """Observed SSC and discharge distributions, La Nina vs El Nino.

    Two panels, never a dual axis: SSC and discharge have different units and
    different scales, so sharing one y-axis would be meaningless and sharing two
    would be the single most misleading thing a chart can do.

    Log y on both, because SSC spans three orders of magnitude and a linear axis
    hides everything below the flood peaks.
    """
    import matplotlib.pyplot as plt

    def tag(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        d["phase"] = pd.NA
        for name, (a, b) in ENSO_EVENTS.items():
            sel = (d.date >= pd.Timestamp(a)) & (d.date <= pd.Timestamp(b))
            d.loc[sel, "phase"] = name
        return d.dropna(subset=["phase"])

    st, dt = tag(sed), tag(dis)
    phases = list(ENSO_EVENTS)
    colours = {phases[0]: BLUE, phases[1]: ORANGE}

    # Only stations observed in BOTH phases -- otherwise the comparison mixes a
    # climate signal with a change in which part of the basin was measured.
    def common(d: pd.DataFrame) -> list[str]:
        g = d.groupby(["station", "phase"]).size().unstack(fill_value=0)
        g = g.reindex(columns=phases, fill_value=0)
        return sorted(g.index[(g >= min_days).all(axis=1)])

    cs, cd = common(st), common(dt)
    logger.info("stations observed in both phases: %d sediment, %d discharge",
                len(cs), len(cd))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), facecolor=SURFACE)

    for ax, d, keep, ylab, title in (
        (axes[0], st, cs, "SSC (mg/L)", "Suspended sediment concentration"),
        (axes[1], dt, cd, "Discharge (m$^3$/s)", "Discharge"),
    ):
        d = d[d.station.isin(keep)]
        data = [d.loc[d.phase == p, "value"].dropna() for p in phases]
        data = [x[x > 0] for x in data]

        parts = ax.boxplot(
            data, positions=[0, 1], widths=0.5, patch_artist=True,
            showfliers=False, medianprops=dict(color=SURFACE, linewidth=2),
            whiskerprops=dict(color=INK_MUTED, linewidth=1),
            capprops=dict(color=INK_MUTED, linewidth=1),
        )
        for patch, p in zip(parts["boxes"], phases, strict=True):
            patch.set_facecolor(colours[p])
            patch.set_edgecolor(SURFACE)      # 2px surface gap between fills
            patch.set_linewidth(2)

        ax.set_yscale("log")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([p.replace(" ", "\n", 1) for p in phases], fontsize=9)
        _style(ax, title, "", ylab)

        # Direct labels: the medians, so identity is never colour-alone.
        for i, x in enumerate(data):
            if len(x):
                med = float(np.median(x))
                ax.annotate(f"{med:,.0f}", (i, med), textcoords="offset points",
                            xytext=(0, 10), ha="center", fontsize=9,
                            color=INK, fontweight="bold")
        n = "  ".join(f"n={len(x):,}" for x in data)
        ax.annotate(n, (0.5, 0.02), xycoords="axes fraction", ha="center",
                    fontsize=8, color=INK_MUTED)

    fig.suptitle(
        f"ENSO contrast in the observations alone ({len(cs)} sediment, "
        f"{len(cd)} discharge stations measured in both phases)",
        color=INK, fontsize=11.5, x=0.055, ha="left", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(dest, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    logger.info("wrote %s", dest)
    return cs, cd


# ---------------------------------------------------------------------------
# 3. rating curves
# ---------------------------------------------------------------------------

def plot_rating_curves(sed: pd.DataFrame, dis: pd.DataFrame, dest,
                       names: dict[str, str] | None = None,
                       min_pairs: int = 40, max_panels: int = 9):
    """SSC vs Q per station, log-log, coloured by ENSO phase.

    The empirical baseline the model has to beat. A fitted power law
    SSC = a Q^b is the classic sediment rating curve; the scatter around it is
    the part a rating curve cannot explain and a process model should.

    Points are coloured by ENSO phase using the same two slots as figure 2, so
    colour means the same thing across the set -- colour follows the entity, not
    the panel.
    """
    import matplotlib.pyplot as plt

    s = sed.copy()
    d = dis.copy()
    s["date"] = pd.to_datetime(s["date"])
    d["date"] = pd.to_datetime(d["date"])
    merged = s.merge(d, on=["station", "date"], suffixes=("_ssc", "_q"))
    merged = merged[(merged.value_ssc > 0) & (merged.value_q > 0)]

    counts = merged.groupby("station").size().sort_values(ascending=False)
    keep = counts[counts >= min_pairs].index[:max_panels]
    if not len(keep):
        logger.warning("no station has >= %d paired SSC/Q days", min_pairs)
        return pd.DataFrame()

    phases = list(ENSO_EVENTS)
    colours = {phases[0]: BLUE, phases[1]: ORANGE}

    ncol = 3
    nrow = int(np.ceil(len(keep) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.5 * nrow),
                             facecolor=SURFACE, squeeze=False)
    rows = []

    for k, code in enumerate(keep):
        ax = axes[k // ncol][k % ncol]
        m = merged[merged.station == code]

        # Everything outside the two event windows, in muted ink -- context, not
        # a third category, so it gets no categorical hue.
        ax.scatter(m.value_q, m.value_ssc, s=9, c=INK_MUTED, alpha=0.28,
                   linewidths=0, zorder=2, label="other years")
        for p in phases:
            a, b = ENSO_EVENTS[p]
            sel = m[(m.date >= pd.Timestamp(a)) & (m.date <= pd.Timestamp(b))]
            if len(sel):
                ax.scatter(sel.value_q, sel.value_ssc, s=22, c=colours[p],
                           edgecolors=SURFACE, linewidths=0.8, zorder=4, label=p)

        # Power-law fit in log space.
        lq, ls = np.log10(m.value_q), np.log10(m.value_ssc)
        beta, log_a = np.polyfit(lq, ls, 1)
        xs = np.logspace(lq.min(), lq.max(), 50)
        ax.plot(xs, 10 ** log_a * xs ** beta, color=INK, linewidth=2,
                zorder=5, alpha=0.75)
        r = float(np.corrcoef(lq, ls)[0, 1])

        ax.set_xscale("log")
        ax.set_yscale("log")
        label = (names or {}).get(code, code)
        _style(ax, f"{label}\nSSC = {10 ** log_a:.2g} Q$^{{{beta:.2f}}}$   r={r:.2f}",
               "Q (m$^3$/s)", "SSC (mg/L)")
        rows.append(dict(station=code, name=label, n=len(m), a=10 ** log_a,
                         beta=beta, r=r))

    for k in range(len(keep), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9,
               labelcolor=INK_2, bbox_to_anchor=(0.99, 1.005), ncol=3)
    fig.suptitle("Sediment rating curves — the empirical baseline the model must beat",
                 color=INK, fontsize=11.5, x=0.02, ha="left", y=1.01)
    fig.tight_layout()
    fig.savefig(dest, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    logger.info("wrote %s", dest)
    return pd.DataFrame(rows)
