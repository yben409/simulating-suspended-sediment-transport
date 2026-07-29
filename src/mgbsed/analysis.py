"""Event analysis: the tables and numbers the paper actually reports.

Reproduces, for the Magdalena 2016-2017, the analyses of Fagundes et al. (2026):

  Table 2 analogue   :func:`event_peak_table`      Q, SSC and QSS around each peak
  Table 3 analogue   :func:`station_peak_table`    maximum QSS per station/river
  Sec. 4.2.3         :func:`event_totals`          total load delivered per event
  Sec. 4.2.3         :func:`tributary_contribution` share of load by tributary
  Sec. 4.2.3         :func:`longterm_comparison`   peak vs long-term mean ratio
  Sec. 4.2.3         :func:`hysteresis_pattern`    clockwise / counter-clockwise /
                                                   figure-eight classification
  Sec. 4.2.3         :func:`floodplain_retention`  load lost to floodplain storage

Two framing points to carry into any reporting built on this module.

First, these are **suspended** loads. Sand moving as bedload is excluded, exactly
as in the paper, so every total here understates the true sediment flux.

Second, the paper's headline comparisons (a peak "63 times" the long-term mean;
2024 "three times" September 2023) are ratios *of simulated values to other
simulated values*. They inherit the model's biases, which largely cancel in a
ratio -- that is what makes them the most defensible numbers in the study, and why
they should be preferred over absolute tonnages when the sediment calibration is
weak.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config, Event
from .model.basin import BasinData
from .model.simulate import SimulationResult

logger = logging.getLogger("mgbsed.analysis")

KT = 1.0e3          # tonnes per kilotonne
MT = 1.0e6          # tonnes per megatonne


# ---------------------------------------------------------------------------
# per-event peak tables
# ---------------------------------------------------------------------------


def event_peak_table(
    result: SimulationResult,
    basin: BasinData,
    events: list[Event],
    station_code: str,
    days_around_peak: int = 4,
) -> pd.DataFrame:
    """Q, SSC and QSS on the days around each event's peak, at one station.

    The analogue of the paper's Table 2 (which listed four days per event at the
    Guaiba entrance). The peak day is located on **QSS**, not Q: the paper's
    central observation is that the two do not coincide -- November 2023 had the
    higher discharge but September 2023 the higher sediment load.
    """
    reach = basin.reach_of(station_code)
    rows = []

    for ev in events:
        window = (result.time >= ev.start) & (result.time <= ev.end)
        if not window.any():
            logger.warning("event %s has no simulated days; skipped", ev.key)
            continue

        idx = np.flatnonzero(window)
        qss = result.qss_t_day[idx, reach]
        peak_local = int(np.argmax(qss))
        peak_global = idx[peak_local]

        lo = max(peak_global - days_around_peak // 2, idx[0])
        hi = min(lo + days_around_peak, idx[-1] + 1)

        for k in range(lo, hi):
            rows.append({
                "event": ev.key,
                "event_label": ev.label,
                "date": result.time[k],
                "q_m3s": float(result.q_m3s[k, reach]),
                "ssc_mg_l": float(result.ssc_mg_l[k, reach]),
                "qss_t_day": float(result.qss_t_day[k, reach]),
                "is_peak": bool(k == peak_global),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Mean QSS over each event's reported window, as in the paper's last column.
    df["qss_window_mean"] = df.groupby("event")["qss_t_day"].transform("mean")
    return df


def station_peak_table(
    result: SimulationResult,
    basin: BasinData,
    events: list[Event],
    stations: dict[str, str] | None = None,
    units: str = "kt/day",
) -> pd.DataFrame:
    """Maximum simulated QSS per station for each event -- the paper's Table 3.

    ``stations`` maps a display label to a station code; defaults to every station
    with a reach mapping. Values in kt/day to match the paper.
    """
    if stations is None:
        stations = {code: code for code in (basin.station_reach or {})}
    if not stations:
        raise ValueError("no stations available; build the station->reach mapping first")

    divisor = KT if units == "kt/day" else 1.0
    rows = []

    for label, code in stations.items():
        try:
            reach = basin.reach_of(code)
        except KeyError:
            logger.warning("station %s (%s) has no reach mapping; skipped", label, code)
            continue

        row: dict[str, object] = {"station": label, "code": code}
        for ev in events:
            window = (result.time >= ev.start) & (result.time <= ev.end)
            row[ev.key] = (
                float(result.qss_t_day[window, reach].max() / divisor) if window.any() else np.nan
            )
        row["upstream_area_km2"] = float(basin.network.upstream_area_m2[reach] * 1e-6)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("station")
    df.attrs["units"] = units
    return df


# ---------------------------------------------------------------------------
# event totals
# ---------------------------------------------------------------------------


def event_totals(
    result: SimulationResult,
    basin: BasinData,
    station_code: str,
    events: list[Event],
    rise_threshold_kt_day: float | None = None,
    sediment_density_kg_m3: float = 2000.0,
) -> pd.DataFrame:
    """Total suspended load delivered per event, plus the mobilised volume.

    The paper integrated from the day QSS began to rise to the day it returned to
    baseline (27 April to 5 June 2024, giving 4,895,400 t) rather than over fixed
    calendar bounds. Pass ``rise_threshold_kt_day`` to reproduce that behaviour:
    the window is then extended outward from the event peak until QSS drops below
    the threshold.

    The volume conversion uses a **bulk deposit** density (2,000 kg/m3, as in the
    paper), not the 2,650 kg/m3 mineral grain density -- deposits contain pore
    space. Mixing the two is a 30% error in any dredging-volume statement.
    """
    reach = basin.reach_of(station_code)
    qss = result.qss_t_day[:, reach]
    rows = []

    for ev in events:
        mask = (result.time >= ev.start) & (result.time <= ev.end)
        if not mask.any():
            continue
        idx = np.flatnonzero(mask)

        if rise_threshold_kt_day is not None:
            thr = rise_threshold_kt_day * KT
            peak = idx[int(np.argmax(qss[idx]))]
            lo = peak
            while lo > 0 and qss[lo - 1] > thr:
                lo -= 1
            hi = peak
            while hi < len(qss) - 1 and qss[hi + 1] > thr:
                hi += 1
            idx = np.arange(lo, hi + 1)

        total_t = float(qss[idx].sum())
        rows.append({
            "event": ev.key,
            "event_label": ev.label,
            "kind": ev.kind,
            "window_start": result.time[idx[0]],
            "window_end": result.time[idx[-1]],
            "n_days": int(idx.size),
            "total_load_t": total_t,
            "total_load_Mt": total_t / MT,
            "peak_qss_t_day": float(qss[idx].max()),
            "peak_qss_kt_day": float(qss[idx].max() / KT),
            "peak_date": result.time[idx[int(np.argmax(qss[idx]))]],
            "mean_qss_t_day": float(qss[idx].mean()),
            "volume_hm3": total_t * 1000.0 / sediment_density_kg_m3 / 1.0e6,
        })

    df = pd.DataFrame(rows)
    if len(df) > 1:
        largest = df["total_load_t"].max()
        df["ratio_to_largest"] = df["total_load_t"] / largest
    return df


def longterm_comparison(
    event_peak_t_day: float,
    longterm_mean_t_day: float,
) -> dict[str, float]:
    """The paper's headline ratio: peak QSS relative to the long-term mean.

    They reported 461 kt/day against a 1975-2015 simulated mean of 7.3 kt/day,
    i.e. ~63x. Reproduce that here with a mean computed over
    ``calibration.longterm_start..longterm_end`` from a *separate* long-period run,
    never from the two target years -- a 2016-2017 mean would be contaminated by
    the very events being compared against it.
    """
    if longterm_mean_t_day <= 0:
        raise ValueError("long-term mean must be positive")
    return {
        "peak_t_day": float(event_peak_t_day),
        "peak_kt_day": float(event_peak_t_day / KT),
        "longterm_mean_t_day": float(longterm_mean_t_day),
        "longterm_mean_kt_day": float(longterm_mean_t_day / KT),
        "ratio": float(event_peak_t_day / longterm_mean_t_day),
    }


def longterm_mean_qss(
    result: SimulationResult, basin: BasinData, station_code: str
) -> float:
    """Mean QSS [t/day] over an entire simulation -- for the denominator above."""
    reach = basin.reach_of(station_code)
    return float(np.nanmean(result.qss_t_day[:, reach]))


# ---------------------------------------------------------------------------
# tributary contributions
# ---------------------------------------------------------------------------


def tributary_contribution(
    result: SimulationResult,
    basin: BasinData,
    outlet_code: str,
    tributary_codes: dict[str, str],
    events: list[Event],
    basis: str = "total",
) -> pd.DataFrame:
    """Each tributary's share of the load arriving at the outlet.

    The paper's equivalent statement: the Taquari-Antas supplied 58% of the load in
    November 2023 and 66% in September 2023 and May 2024, the Jacui 27% and 30%.
    For the Magdalena the corresponding split is Cauca vs Middle/Upper Magdalena.

    ``basis="total"`` uses integrated load over the event window (the more
    meaningful measure); ``basis="peak"`` uses peak QSS, which is what a
    Table 3-style comparison shows.

    Shares will not sum to 100%, and both directions of discrepancy are physical:
    ungauged sub-basins add load, floodplain deposition between the confluence and
    the outlet removes it. On the Magdalena the second effect is large -- the
    Depresion Momposina sits exactly there -- so expect the sum to fall well short
    of 100% and read the gap as retention, not as a bug.
    """
    outlet_reach = basin.reach_of(outlet_code)
    rows = []

    for ev in events:
        mask = (result.time >= ev.start) & (result.time <= ev.end)
        if not mask.any():
            continue

        if basis == "total":
            outlet_value = float(result.qss_t_day[mask, outlet_reach].sum())
        elif basis == "peak":
            outlet_value = float(result.qss_t_day[mask, outlet_reach].max())
        else:
            raise ValueError("basis must be 'total' or 'peak'")

        row: dict[str, object] = {
            "event": ev.key,
            "event_label": ev.label,
            "basis": basis,
            "outlet_load": outlet_value,
        }
        accounted = 0.0
        for name, code in tributary_codes.items():
            try:
                r = basin.reach_of(code)
            except KeyError:
                logger.warning("tributary %s (%s) has no reach mapping", name, code)
                continue
            series = result.qss_t_day[mask, r]
            value = float(series.sum()) if basis == "total" else float(series.max())
            row[f"{name}_load"] = value
            row[f"{name}_pct"] = 100.0 * value / outlet_value if outlet_value > 0 else np.nan
            accounted += value

        row["accounted_pct"] = 100.0 * accounted / outlet_value if outlet_value > 0 else np.nan
        row["unaccounted_pct"] = 100.0 - row["accounted_pct"]
        rows.append(row)

    return pd.DataFrame(rows)


def floodplain_retention(
    result: SimulationResult,
    basin: BasinData,
    upstream_codes: list[str],
    downstream_code: str,
    events: list[Event],
) -> pd.DataFrame:
    """Load lost between a set of upstream gauges and a downstream gauge.

    The paper reported the QSS peak dropping by ~160 kt/day between the
    Jacui-Taquari confluence and the Guaiba, and attributed it to floodplain
    storage. This computes the same difference, and also reports the model's own
    accounted deposition from :attr:`SimulationResult.deposited_t_day` over the
    intervening reaches -- if the two disagree badly, the difference is routing
    lag rather than genuine retention, so check both.
    """
    dn_reach = basin.reach_of(downstream_code)
    up_reaches = [basin.reach_of(c) for c in upstream_codes]
    rows = []

    for ev in events:
        mask = (result.time >= ev.start) & (result.time <= ev.end)
        if not mask.any():
            continue

        up_total = float(sum(result.qss_t_day[mask, r].sum() for r in up_reaches))
        dn_total = float(result.qss_t_day[mask, dn_reach].sum())
        up_peak = float(sum(result.qss_t_day[mask, r].max() for r in up_reaches))
        dn_peak = float(result.qss_t_day[mask, dn_reach].max())
        deposited = float(result.deposited_t_day[mask, :].sum())

        rows.append({
            "event": ev.key,
            "event_label": ev.label,
            "upstream_total_t": up_total,
            "downstream_total_t": dn_total,
            "retained_t": up_total - dn_total,
            "retention_pct": 100.0 * (up_total - dn_total) / up_total if up_total > 0 else np.nan,
            "upstream_peak_kt_day": up_peak / KT,
            "downstream_peak_kt_day": dn_peak / KT,
            "peak_attenuation_kt_day": (up_peak - dn_peak) / KT,
            "basin_deposited_t": deposited,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# hysteresis
# ---------------------------------------------------------------------------


def hysteresis_pattern(
    result: SimulationResult,
    basin: BasinData,
    station_code: str,
    event: Event,
    min_points: int = 8,
) -> dict[str, object]:
    """Classify the Q-SSC loop as clockwise, counter-clockwise or figure-eight.

    Method: normalise Q and SSC to [0, 1] over the event, then compute the signed
    area of the closed loop with the shoelace formula. Negative area is clockwise
    in (Q, SSC) axes -- sediment peaking *before* water, the signature of a rapidly
    exhausted near-channel source. Positive is counter-clockwise -- sediment
    arriving late, typical of a distant or supply-unlimited source.

    A figure-eight is detected when the loop changes rotational direction partway
    through, so the two halves have opposing signed areas of comparable size. The
    paper found exactly this for May 2024, where the Taquari and Jacui peaks were
    interspersed.

    Returns the classification plus the diagnostics behind it, so a borderline
    call can be inspected rather than trusted.
    """
    reach = basin.reach_of(station_code)
    mask = (result.time >= event.start) & (result.time <= event.end)
    if mask.sum() < min_points:
        return {"event": event.key, "pattern": "insufficient_data",
                "n_points": int(mask.sum())}

    q = result.q_m3s[mask, reach].astype(float)
    s = result.ssc_mg_l[mask, reach].astype(float)

    def norm(a: np.ndarray) -> np.ndarray:
        span = a.max() - a.min()
        return (a - a.min()) / span if span > 0 else np.zeros_like(a)

    qn, sn = norm(q), norm(s)

    def signed_area(x: np.ndarray, y: np.ndarray) -> float:
        # Shoelace over the open path, closed implicitly by np.roll.
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    total_area = signed_area(qn, sn)
    half = len(qn) // 2
    a1 = signed_area(qn[:half], sn[:half])
    a2 = signed_area(qn[half:], sn[half:])

    peak_lag_days = float(int(np.argmax(s)) - int(np.argmax(q)))

    opposing = (a1 * a2 < 0) and (min(abs(a1), abs(a2)) > 0.15 * max(abs(a1), abs(a2), 1e-9))
    if opposing:
        pattern = "figure_eight"
    elif abs(total_area) < 0.01:
        pattern = "linear_no_loop"
    elif total_area < 0:
        pattern = "clockwise"
    else:
        pattern = "counterclockwise"

    interpretation = {
        "clockwise": "SSC peaks before Q -- near-channel supply, exhausted early",
        "counterclockwise": "SSC peaks after Q -- distant or supply-unlimited source",
        "figure_eight": "loop reverses mid-event -- interspersed tributary peaks",
        "linear_no_loop": "no appreciable hysteresis",
        "insufficient_data": "too few days to classify",
    }[pattern]

    return {
        "event": event.key,
        "event_label": event.label,
        "station": station_code,
        "pattern": pattern,
        "interpretation": interpretation,
        "loop_area": total_area,
        "first_half_area": a1,
        "second_half_area": a2,
        "ssc_peak_lag_days": peak_lag_days,
        "n_points": int(mask.sum()),
    }


def hysteresis_table(
    result: SimulationResult,
    basin: BasinData,
    station_code: str,
    events: list[Event],
) -> pd.DataFrame:
    return pd.DataFrame([
        hysteresis_pattern(result, basin, station_code, ev) for ev in events
    ])


# ---------------------------------------------------------------------------
# spatial output
# ---------------------------------------------------------------------------


def spatial_event_maxima(
    result: SimulationResult, events: list[Event]
) -> pd.DataFrame:
    """Per-reach maximum QSS for each event -- the data behind the paper's Fig. 10.

    Returns a frame indexed by reach id with one column per event, ready to join to
    the unit-catchment GeoPackage for mapping.
    """
    data = {"reach": result.reach_ids}
    for ev in events:
        mask = (result.time >= ev.start) & (result.time <= ev.end)
        data[ev.key] = (result.qss_t_day[mask, :].max(axis=0) if mask.any()
                        else np.full(result.qss_t_day.shape[1], np.nan))
    return pd.DataFrame(data).set_index("reach")


def specific_sediment_yield(
    result: SimulationResult,
    basin: BasinData,
    events: list[Event],
) -> pd.DataFrame:
    """Area-normalised yield [t/km2] per reach and event.

    The paper's conclusion that the Taquari-Antas contributes most sediment
    "relative to its drainage area" is a specific-yield statement, not a total-load
    one. Normalising by area is what makes steep, small headwater basins comparable
    to large lowland ones -- and in the Magdalena it is what should reveal the
    Andean Cauca and upper Magdalena headwaters as the dominant sources.
    """
    area_km2 = basin.network.upstream_area_m2 * 1e-6
    data = {"reach": result.reach_ids, "upstream_area_km2": area_km2}

    for ev in events:
        mask = (result.time >= ev.start) & (result.time <= ev.end)
        if not mask.any():
            data[f"{ev.key}_yield_t_km2"] = np.nan
            continue
        total = result.qss_t_day[mask, :].sum(axis=0)
        data[f"{ev.key}_yield_t_km2"] = total / np.maximum(area_km2, 1e-6)

    return pd.DataFrame(data).set_index("reach")


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------


def write_report(
    cfg: Config,
    result: SimulationResult,
    basin: BasinData,
    outlet_code: str,
    tributary_codes: dict[str, str],
    longterm_mean_t_day: float | None = None,
    dest: str | None = None,
) -> str:
    """Assemble the full set of event analyses into one Markdown report."""
    events = cfg.events
    lines: list[str] = [
        f"# Sediment transport analysis -- {cfg.name}",
        "",
        f"Simulated period: {result.time[0].date()} to {result.time[-1].date()}",
        f"Basin area: {basin.total_area_km2():,.0f} km2 in {basin.n_cat} unit catchments",
        f"Outlet station: {outlet_code}",
        "",
        "> All loads are **suspended** load (clay + silt). Sand bedload is excluded,",
        "> as in Fagundes et al. (2026), so totals understate the true sediment flux.",
        "",
        "## Model diagnostics",
        "",
    ]
    for k, v in result.diagnostics.items():
        lines.append(f"- `{k}`: {v:.6g}")

    lines += ["", "## Event totals", "", event_totals(result, basin, outlet_code, events)
              .round(3).to_markdown(index=False)]

    lines += ["", "## Peak QSS by station (kt/day) -- Table 3 analogue", "",
              station_peak_table(result, basin, events).round(2).to_markdown()]

    lines += ["", "## Tributary contributions", "",
              tributary_contribution(result, basin, outlet_code, tributary_codes, events)
              .round(2).to_markdown(index=False)]

    lines += ["", "## Hysteresis patterns", "",
              hysteresis_table(result, basin, outlet_code, events)
              [["event_label", "pattern", "interpretation", "ssc_peak_lag_days"]]
              .to_markdown(index=False)]

    if longterm_mean_t_day:
        lines += ["", "## Comparison against the long-term mean", ""]
        for ev in events:
            mask = (result.time >= ev.start) & (result.time <= ev.end)
            if not mask.any():
                continue
            peak = float(result.qss_t_day[mask, basin.reach_of(outlet_code)].max())
            c = longterm_comparison(peak, longterm_mean_t_day)
            lines.append(
                f"- **{ev.label}**: peak {c['peak_kt_day']:.1f} kt/day = "
                f"{c['ratio']:.1f}x the long-term mean "
                f"({c['longterm_mean_kt_day']:.2f} kt/day)"
            )

    text = "\n".join(lines)
    if dest:
        from pathlib import Path

        p = Path(dest)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        logger.info("report written to %s", p)
    return text
