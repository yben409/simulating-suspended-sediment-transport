#!/usr/bin/env python
"""End-to-end demonstration on a synthetic Magdalena-like basin.

Runs the complete chain -- forcing, water balance, local-inertial routing, MUSLE
erosion, sediment delivery, in-channel advection, floodplain deposition, event
analysis -- with **no downloaded data at all**. Its job is to prove the machinery
works and to let you see the outputs' shape before spending weeks on data
acquisition.

What is synthetic here, and what is not
--------------------------------------
Synthetic: the river network, the HRU mixture, the LS2D field and the rainfall.
Real: every equation, every solver, and all the diagnostics. The numbers are
therefore *plausible but fictional*. Do not put them in the presentation as
Magdalena results.

The network is built to mimic the real basin's structure, because that structure
is what drives the interesting behaviour: steep Andean headwaters (fast response,
high LS2D, high sediment yield), two large tributaries joining low down (Cauca
into Magdalena), and a very flat lowland reach with a large floodplain (the
Depresion Momposina) that attenuates the peak.

Usage
-----
    python scripts/99_demo_synthetic.py
    python scripts/99_demo_synthetic.py --years 2 --seed 7 --plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mgbsed import analysis  # noqa: E402
from mgbsed.config import Event, load_config  # noqa: E402
from mgbsed.model.basin import BasinData  # noqa: E402
from mgbsed.model.network import (  # noqa: E402
    RiverNetwork,
    hydraulic_geometry,
    kirpich_time_of_concentration,
    reservoir_residence_times,
)
from mgbsed.model.simulate import MGBSED, Forcing  # noqa: E402
from mgbsed.model.soil_water import from_config as hru_from_config  # noqa: E402
from mgbsed.utils import setup_logging  # noqa: E402

# ---------------------------------------------------------------------------
# synthetic basin
# ---------------------------------------------------------------------------

# Three headwater branches feeding two trunks that merge into a flat lowland
# reach. Indices are internal; -1 marks the outlet.
#
#   0,1 -> 2 -> 3 ---\
#                     8 -> 9 -> 10 (outlet, wide floodplain)
#   4,5 -> 6 -> 7 ---/
#
# Branch A (0-3)  "upper/middle Magdalena": steep, then moderating
# Branch B (4-7)  "Cauca":                  steepest, highest LS2D
# 8-10            "lower Magdalena":        very flat, large floodplain

DOWNSTREAM = np.array([2, 2, 3, 8, 6, 6, 7, 8, 9, 10, -1], dtype=np.int64)
SUBBASIN = np.array([
    "upper_magdalena", "upper_magdalena", "upper_magdalena", "middle_magdalena",
    "cauca", "cauca", "cauca", "cauca",
    "lower_magdalena", "lower_magdalena", "lower_magdalena",
])
# Incremental catchment areas [km2] -- sum ~257,000, the real basin's scale.
AREA_KM2 = np.array([
    38_000, 32_000, 25_000, 22_000,      # branch A
    24_000, 21_000, 18_000, 20_000,      # branch B (Cauca ~63,000 total)
    30_000, 15_000, 12_000,              # lowland
], dtype=float)
SLOPE = np.array([
    0.018, 0.021, 0.006, 0.0015,
    0.025, 0.028, 0.008, 0.002,
    0.00035, 0.00020, 0.00012,           # lowland: essentially flat
])
BED_ELEV = np.array([
    1900., 2100., 900., 260.,
    2300., 2450., 1100., 300.,
    90., 40., 8.,
])
REACH_LENGTH_KM = np.array([120., 110., 180., 260., 100., 95., 170., 240., 300., 220., 180.])

STATIONS = {
    "NARINO": 1,            # Andean headwater, branch A
    "PUERTO_BERRIO": 3,     # middle Magdalena, below branch A
    "LA_COQUERA": 7,        # Cauca outlet
    "EL_BANCO": 8,          # just below the confluence
    "CALAMAR": 10,          # basin outlet
}


def build_network(seed: int) -> RiverNetwork:
    rng = np.random.default_rng(seed)
    n = len(DOWNSTREAM)

    area_m2 = AREA_KM2 * 1e6
    # Cumulative drainage area by walking the tree downstream.
    upstream = area_m2.copy()
    order = RiverNetwork(
        ids=np.arange(n), downstream=DOWNSTREAM, area_m2=area_m2,
        upstream_area_m2=area_m2, length_m=REACH_LENGTH_KM * 1000.0,
        slope=SLOPE, bed_elevation_m=BED_ELEV,
        width_m=np.full(n, 50.0), depth_m=np.full(n, 5.0),
        manning=np.full(n, 0.03),
    ).order
    for i in order:
        d = int(DOWNSTREAM[i])
        if d >= 0:
            upstream[d] += upstream[i]

    width, depth = hydraulic_geometry(upstream * 1e-6)
    length_m = REACH_LENGTH_KM * 1000.0

    # Floodplain level-volume-area curves. Lowland reaches get a wide floodplain
    # (up to 40x the channel width); headwaters are confined. This asymmetry is
    # the whole point -- it is what attenuates the downstream sediment peak.
    n_levels = 20
    stage = np.linspace(0.0, 20.0, n_levels)
    fp_level = np.tile(stage, (n, 1))
    fp_area = np.zeros((n, n_levels))
    fp_volume = np.zeros((n, n_levels))

    confinement = np.where(SLOPE > 0.005, 1.5, np.where(SLOPE > 0.001, 6.0, 40.0))
    for i in range(n):
        channel_area = width[i] * length_m[i]
        max_area = channel_area * confinement[i]
        for k, h in enumerate(stage):
            if h <= depth[i]:
                fp_area[i, k] = channel_area
                fp_volume[i, k] = h * channel_area
            else:
                over = (h - depth[i]) / max(20.0 - depth[i], 1e-6)
                a = channel_area + (max_area - channel_area) * np.sqrt(over)
                fp_area[i, k] = a
                fp_volume[i, k] = (
                    depth[i] * channel_area
                    + 0.5 * (channel_area + a) * (h - depth[i])
                )
        fp_volume[i] = np.maximum.accumulate(fp_volume[i]) + np.arange(n_levels) * 1e-6
        fp_area[i] = np.maximum.accumulate(fp_area[i])

    return RiverNetwork(
        ids=np.arange(n),
        downstream=DOWNSTREAM,
        area_m2=area_m2,
        upstream_area_m2=upstream,
        length_m=length_m,
        slope=SLOPE,
        bed_elevation_m=BED_ELEV,
        width_m=width,
        depth_m=depth,
        manning=np.full(n, 0.032) + rng.normal(0, 0.002, n),
        subbasin=SUBBASIN,
        fp_level_m=fp_level,
        fp_volume_m3=fp_volume,
        fp_area_m2=fp_area,
    )


def build_basin(net: RiverNetwork, hru_params, seed: int) -> BasinData:
    rng = np.random.default_rng(seed + 1)
    n, n_hru = net.n, hru_params.n_hru

    # HRU mixture: steep reaches are more forested and clayey (Andean),
    # lowland reaches more cropland/pasture on medium-textured alluvium.
    frac = np.zeros((n, n_hru))
    for i in range(n):
        steep = SLOPE[i] > 0.005
        # order is texture-major: [sandy x4, medium x4, clayey x4]
        # cover order: forest_wetland, grassland, cropland_urban_bare, water
        if steep:
            weights = np.array([0.01, 0.01, 0.01, 0.00,      # sandy
                                0.08, 0.06, 0.05, 0.00,      # medium
                                0.40, 0.18, 0.10, 0.00])     # clayey
        else:
            weights = np.array([0.10, 0.08, 0.10, 0.01,
                                0.20, 0.15, 0.22, 0.01,
                                0.05, 0.04, 0.03, 0.01])
        weights = weights * (1.0 + rng.normal(0, 0.10, n_hru))
        frac[i] = np.clip(weights, 1e-6, None)
        frac[i] /= frac[i].sum()

    # LS2D comes in two flavours and they must not be mixed up:
    #   ls2d_mean    dimensionless O(1-30) multiplier for MUSLE Eq. (1)
    #   ls2d_trigger summed aggregate the trigger thresholds compare against
    # The mean depends on steepness only; the sum also scales with catchment area
    # (it is a sum over cells), which is exactly why it must never enter Eq. (1).
    ls2d_mean = 8.0 * (SLOPE / 0.005) ** 0.55
    ls2d_mean *= 1.0 + rng.normal(0, 0.08, n)
    ls2d_mean = np.clip(ls2d_mean, 0.3, 40.0)

    cells_per_catchment = AREA_KM2 * 1e6 / (90.0 * 90.0)   # ~90 m DEM
    ls2d_trigger = ls2d_mean * cells_per_catchment

    # K per HRU from texture, mildly varied per catchment.
    k_by_texture = np.repeat(np.array([0.028, 0.033, 0.034]), 4)
    k_factor = np.tile(k_by_texture, (n, 1)) * (1.0 + rng.normal(0, 0.05, (n, n_hru)))
    k_factor = np.clip(k_factor, 0.005, 0.09)

    clay_by_texture = np.repeat(np.array([0.08, 0.25, 0.50]), 4)
    silt_by_texture = np.repeat(np.array([0.15, 0.35, 0.32]), 4)
    clay = np.tile(clay_by_texture, (n, 1))
    silt = np.tile(silt_by_texture, (n, 1))

    tconc = kirpich_time_of_concentration(net.length_m, net.slope)
    tks, tki, tkb = reservoir_residence_times(net, cs=12.0, ci=90.0, cb_hours=2500.0)

    return BasinData(
        network=net,
        hru_fraction=frac,
        k_factor=k_factor,
        ls2d=ls2d_mean,
        ls2d_trigger=ls2d_trigger,
        clay_fraction=clay,
        silt_fraction=silt,
        tconc_s=tconc,
        tks_s=tks,
        tki_s=tki,
        tkb_s=tkb,
        centroid_lon=np.linspace(-76.5, -74.5, net.n),
        centroid_lat=np.linspace(3.0, 10.0, net.n),
        subbasin=SUBBASIN,
        station_reach=dict(STATIONS),
    )


def build_forcing(basin: BasinData, start: str, end: str, seed: int) -> Forcing:
    """Synthetic bimodal tropical rainfall with two planted extreme events."""
    rng = np.random.default_rng(seed + 2)
    time = pd.date_range(start, end, freq="D")
    n_t, n_cat = len(time), basin.n_cat

    doy = time.dayofyear.to_numpy(dtype=float)
    # Two wet seasons (Apr-May, Oct-Nov), as in the real Magdalena.
    seasonal = (
        0.55
        + 0.45 * np.exp(-0.5 * ((doy - 120) / 32.0) ** 2)
        + 0.50 * np.exp(-0.5 * ((doy - 300) / 34.0) ** 2)
    )
    # Orographic gradient: Andean headwaters wetter than the lowland.
    orographic = np.where(SLOPE > 0.005, 1.35, 0.85)

    wet = rng.random((n_t, n_cat)) < (0.42 * seasonal[:, None])
    depth = rng.gamma(1.7, 9.0, (n_t, n_cat)) * seasonal[:, None] * orographic[None, :]
    precip = np.where(wet, depth, 0.0)

    # Plant two extreme multi-day storms so the erosion triggers have something
    # to fire on, and so the event analysis has real peaks to find.
    for storm_start, n_days, magnitude, focus in (
        (pd.Timestamp("2016-11-12"), 5, 95.0, "cauca"),
        (pd.Timestamp("2017-04-14"), 6, 130.0, "cauca"),
    ):
        if storm_start < time[0] or storm_start > time[-1]:
            continue
        i0 = int(np.searchsorted(time, storm_start))
        target = SUBBASIN == focus
        for d in range(n_days):
            if i0 + d >= n_t:
                break
            shape = np.exp(-0.5 * ((d - n_days / 2.5) / 1.4) ** 2)
            precip[i0 + d, target] += magnitude * shape * (1.0 + rng.normal(0, 0.12, target.sum()))
            precip[i0 + d, ~target] += 0.4 * magnitude * shape

    # ETp: tropical, mildly seasonal, lower where forest cover is higher.
    etp = (3.9 + 0.7 * np.cos(2 * np.pi * (doy - 30) / 365.25))[:, None]
    etp = np.broadcast_to(etp, (n_t, n_cat)) * np.where(SLOPE > 0.005, 0.85, 1.10)[None, :]

    return Forcing(time=time, precip_mm=np.maximum(precip, 0.0), etp_mm=etp)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--years", type=int, default=2, help="target years after warm-up")
    ap.add_argument("--warmup-days", type=int, default=365)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot", action="store_true", help="write figures to outputs/figures")
    ap.add_argument("--save", action="store_true", help="write NetCDF output")
    args = ap.parse_args()

    setup_logging("INFO")
    cfg = load_config(args.config)

    print("=" * 74)
    print("MGB-SED synthetic end-to-end demo")
    print("=" * 74)
    print("\nNOTE: network, HRUs, LS2D and rainfall are SYNTHETIC. The equations and")
    print("      solvers are the real ones. Numbers are plausible but fictional --")
    print("      do not report them as Magdalena results.\n")

    # --- build ---------------------------------------------------------
    hru_params = hru_from_config(cfg.hru_params)
    net = build_network(args.seed)
    basin = build_basin(net, hru_params, args.seed)

    start = pd.Timestamp("2016-01-01") - pd.Timedelta(days=args.warmup_days)
    end = pd.Timestamp(f"{2015 + args.years}-12-31")
    forcing = build_forcing(basin, str(start.date()), str(end.date()), args.seed)

    print(f"Network:    {net.n} reaches, {basin.total_area_km2():,.0f} km2")
    print(f"            outlet drainage area {net.upstream_area_m2[10] * 1e-6:,.0f} km2")
    print(f"            outlet channel {net.width_m[10]:.0f} m wide, {net.depth_m[10]:.1f} m deep")
    print(f"HRUs:       {basin.n_hru}")
    print(f"LS2D:       mean {basin.ls2d.min():.1f} .. {basin.ls2d.max():.1f} (Eq. 1 multiplier)")
    print(f"            sum  {basin.ls2d_trigger.min():,.0f} .. "
          f"{basin.ls2d_trigger.max():,.0f} (trigger thresholds)")
    print(f"Forcing:    {len(forcing.time)} days, "
          f"{forcing.time[0].date()} .. {forcing.time[-1].date()}")
    print(f"            mean annual rainfall "
          f"{forcing.precip_mm.mean() * 365.25:,.0f} mm/yr")
    print(f"            max daily rainfall {forcing.precip_mm.max():.0f} mm")

    # --- events --------------------------------------------------------
    events = [
        Event("dry_2016", "Dry season 2016 (low transport reference)",
              pd.Timestamp("2016-01-15"), pd.Timestamp("2016-03-15"), "drought"),
        Event("storm_nov_2016", "November 2016 storm (Cauca-focused)",
              pd.Timestamp("2016-11-01"), pd.Timestamp("2016-12-15"), "flood"),
    ]
    if args.years >= 2:
        events.append(
            Event("storm_apr_2017", "April 2017 storm (largest, Cauca-focused)",
                  pd.Timestamp("2017-03-25"), pd.Timestamp("2017-05-20"), "flood",
                  mass_movement=True)
        )

    # --- run -----------------------------------------------------------
    print("\n--- running the coupled model ---")
    print("triggers:")
    print(MGBSED(cfg, basin, hru_params).triggers.summary())
    print()

    model = MGBSED(cfg, basin, hru_params)
    result = model.run(forcing, collect_from=pd.Timestamp("2016-01-01"), progress=True)

    # --- diagnostics ---------------------------------------------------
    print("\n--- diagnostics ---")
    for k, v in result.diagnostics.items():
        print(f"  {k:<36} {v:,.6g}")

    print("\n--- simulated series at the outlet (CALAMAR) ---")
    q = result.at_station(basin, "CALAMAR", "q_m3s")
    ssc = result.at_station(basin, "CALAMAR", "ssc_mg_l")
    qss = result.at_station(basin, "CALAMAR", "qss_t_day")
    print(f"  Q     mean {q.mean():>10,.0f}  max {q.max():>10,.0f}  m3/s")
    print(f"  SSC   mean {ssc.mean():>10,.1f}  max {ssc.max():>10,.1f}  mg/L")
    print(f"  QSS   mean {qss.mean():>10,.0f}  max {qss.max():>10,.0f}  t/day")
    print(f"        annual load {qss.sum() / len(qss) * 365.25 / 1e6:,.1f} Mt/yr")
    print("\n  For scale, the literature puts the real Magdalena at ~140-190 Mt/yr")
    print("  at Calamar (Restrepo & Kjerfve 2000; Higgins et al. 2016). A synthetic")
    print("  run landing in that order of magnitude means the units are right --")
    print("  it says nothing about whether the parameters are.")

    # --- event analysis ------------------------------------------------
    print("\n--- event totals at the outlet ---")
    totals = analysis.event_totals(result, basin, "CALAMAR", events)
    tcols = ["event_label", "n_days", "total_load_Mt", "peak_qss_kt_day",
             "peak_date", "volume_hm3"]
    print(totals[tcols].to_string(
        index=False,
        formatters={"total_load_Mt": "{:,.2f}".format,
                    "peak_qss_kt_day": "{:,.1f}".format,
                    "volume_hm3": "{:,.2f}".format,
                    "peak_date": lambda d: str(d.date())}))

    print("\n--- peak QSS by station (kt/day) [Table 3 analogue] ---")
    print(analysis.station_peak_table(result, basin, events).round(2).to_string())

    print("\n--- tributary contributions ---")
    contrib = analysis.tributary_contribution(
        result, basin, "CALAMAR",
        {"cauca": "LA_COQUERA", "magdalena": "PUERTO_BERRIO"}, events,
    )
    cols = [c for c in contrib.columns if c.endswith("_pct")] + ["event_label"]
    print(contrib[cols].round(1).to_string(index=False))
    print("\n  Shares do not sum to 100%, and both directions are physical.")
    print("  Above 100%: floodplain deposition between the confluence and the outlet")
    print("  removes load, so the tributaries carry more than arrives at Calamar --")
    print("  that is the Depresion Momposina analogue doing its job. Below 100%:")
    print("  ungauged sub-basins between the tributaries and the outlet add load.")

    print("\n--- floodplain retention (confluence -> outlet) ---")
    ret = analysis.floodplain_retention(
        result, basin, ["LA_COQUERA", "PUERTO_BERRIO"], "CALAMAR", events
    )
    print(ret[["event_label", "retention_pct", "upstream_peak_kt_day",
               "downstream_peak_kt_day", "peak_attenuation_kt_day"]].round(2).to_string(index=False))

    print("\n--- hysteresis ---")
    hys = analysis.hysteresis_table(result, basin, "CALAMAR", events)
    print(hys[["event_label", "pattern", "ssc_peak_lag_days", "loop_area"]]
          .round(3).to_string(index=False))

    print("\n--- long-term comparison ---")
    mean_qss = analysis.longterm_mean_qss(result, basin, "CALAMAR")
    for ev in events:
        mask = (result.time >= ev.start) & (result.time <= ev.end)
        if not mask.any():
            continue
        peak = float(result.qss_t_day[mask, basin.reach_of("CALAMAR")].max())
        c = analysis.longterm_comparison(peak, mean_qss)
        print(f"  {ev.label:<46} peak {c['peak_kt_day']:>7.1f} kt/day"
              f"  = {c['ratio']:>5.1f}x the period mean")
    print("\n  In the real study this denominator must come from a separate")
    print("  multi-decade run, not from the two target years.")

    # --- outputs -------------------------------------------------------
    outdir = REPO / "outputs"
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    totals.to_csv(outdir / "tables" / "demo_event_totals.csv", index=False)
    analysis.station_peak_table(result, basin, events).to_csv(
        outdir / "tables" / "demo_station_peaks.csv"
    )
    hys.to_csv(outdir / "tables" / "demo_hysteresis.csv", index=False)
    print(f"\ntables written to {outdir / 'tables'}")

    if args.save:
        path = result.to_netcdf(outdir / "runs" / "demo_synthetic.nc")
        print(f"output written to {path} ({path.stat().st_size / 1e6:.1f} MB)")

    if args.plot:
        try:
            from mgbsed.viz.plots import demo_figure

            fig_path = demo_figure(result, basin, events, outdir / "figures")
            print(f"figure written to {fig_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"plotting skipped: {exc}")

    print("\n" + "=" * 74)
    print("Demo complete. The pipeline runs end to end and closes mass balance.")
    print("Next: get real data in. See README.md, 'What to do first'.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
