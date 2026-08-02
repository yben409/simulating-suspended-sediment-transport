"""Stage 1: calibrate the hydrological parameters against observed discharge.

Fits the four global multipliers that control how rainfall is partitioned:

    wm_mult     soil storage capacity   -- how much rain the soil can absorb
    b_mult      Xinanjiang shape        -- how fast the saturated fraction grows
    kbas_mult   baseflow rate           -- groundwater drainage
    kint_mult   interflow rate          -- subsurface stormflow

This has to run before Stages 2-3, and cannot be skipped by fitting alpha
instead. MUSLE is driven by Dsup -- SURFACE runoff -- not total discharge, so a
model can reproduce the hydrograph perfectly with the wrong partition and then
need a compensating alpha to hit the sediment. That alpha would not transfer
between ENSO phases, which is precisely the test this study is built around.

Cost
----
Unlike Stages 2-3, this stage CANNOT use the HydrologyCache: these parameters
change the water state, so every trial re-runs the vertical balance and the
local-inertial routing. At ~184 m and 7,929 reaches that is minutes per trial,
so the search runs on a short window (``--years``) and the winning parameters are
then applied to the full period once.

Objective
---------
Mean KGE over gauges, computed on log-discharge and weighted by drainage area.

Log space because discharge spans four orders of magnitude across these 118
gauges; a linear objective would be decided almost entirely by Calamar. Area
weighting because a gauge draining 250,000 km2 constrains the basin-scale water
balance far more than one draining 500 km2, but the log transform alone would
give them equal say.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("stage1")

BOUNDS = {
    "wm_mult": (0.5, 2.0),
    "b_mult": (0.5, 2.0),
    "kbas_mult": (0.2, 5.0),
    "kint_mult": (0.2, 5.0),
}


def score_discharge(result, obs: pd.DataFrame, station_reach: dict[str, int],
                    area_km2: dict[str, float]) -> tuple[float, pd.DataFrame]:
    from mgbsed.calibration.metrics import evaluate

    sim_time = pd.DatetimeIndex(result.time)
    rows, scores, weights = [], [], []
    for code, reach in station_reach.items():
        if code not in obs.columns:
            continue
        o_all = obs[code]
        common = o_all.dropna().index.intersection(sim_time)
        if len(common) < 180:
            continue
        o = o_all.loc[common].to_numpy(float)
        s = pd.Series(result.q_m3s[:, reach], index=sim_time).loc[common].to_numpy(float)
        keep = np.isfinite(o) & np.isfinite(s) & (o > 0)
        if keep.sum() < 180:
            continue
        o, s = o[keep], s[keep]

        eps = max(np.median(o) * 1e-3, 1e-6)
        m = evaluate(o, s)
        kge_log = evaluate(np.log(o + eps), np.log(np.maximum(s, 0) + eps))["kge"]
        m.update(station=code, n=int(keep.sum()), kge_log=kge_log,
                 obs_mean=float(o.mean()), sim_mean=float(s.mean()),
                 area_km2=area_km2.get(code, np.nan))
        rows.append(m)
        scores.append(kge_log)
        # sqrt of area: full area weighting would still let Calamar dominate.
        weights.append(np.sqrt(max(area_km2.get(code, 1.0), 1.0)))

    if not rows:
        return -np.inf, pd.DataFrame()
    table = pd.DataFrame(rows)
    # Report both. The weighted mean is the objective, but a single unmatchable
    # large gauge can dominate it while most of the network fits well, so the
    # unweighted median is carried alongside as the honest summary of typical fit.
    table.attrs["median_kge_log"] = float(np.median(scores))
    return float(np.average(scores, weights=weights)), table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--basin", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--forcing", default="data/processed/forcing")
    ap.add_argument("--observed", default="data/processed/observed_q_daily.parquet")
    ap.add_argument("--stations", default="data/processed/observed_q_stations.csv")
    ap.add_argument("--out-dir", default="outputs/calibration")
    ap.add_argument("--years", nargs=2, default=["2010-01-01", "2012-12-31"],
                    help="search window; keep it short, each trial is a full run")
    ap.add_argument("--warmup-days", type=int, default=365)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    from mgbsed.config import load_config
    from mgbsed.model.simulate import MGBSED, Forcing
    from mgbsed.model.soil_water import from_config as hru_from_config

    cfg = load_config(args.config)
    with open(args.basin, "rb") as fh:
        basin = pickle.load(fh)
    hp0 = hru_from_config(cfg.hru_params)

    rain = pd.read_parquet(Path(args.forcing) / "precip_mm_day.parquet")
    etp = pd.read_parquet(Path(args.forcing) / "etp_mm_day.parquet")

    start = pd.Timestamp(args.years[0]) - pd.Timedelta(days=args.warmup_days)
    end = pd.Timestamp(args.years[1])
    sel = (rain.index >= start) & (rain.index <= end)
    if sel.sum() < 400:
        raise SystemExit(
            f"only {sel.sum()} forcing days in {start.date()}..{end.date()} -- "
            "build the forcing for this window first"
        )
    rain, etp = rain.loc[sel], etp.loc[sel]
    collect_from = pd.Timestamp(args.years[0])
    logger.info("window %s .. %s (%d days, %d discarded as warm-up)",
                rain.index[0].date(), rain.index[-1].date(), len(rain), args.warmup_days)

    forcing = Forcing(time=rain.index, precip_mm=rain.values, etp_mm=etp.values)

    obs = pd.read_parquet(args.observed)
    obs.columns = [str(c).zfill(10) for c in obs.columns]
    st = pd.read_csv(args.stations, dtype={"station": str})
    st["station"] = st.station.str.zfill(10)
    st = st[st.plausible]
    station_reach = dict(zip(st.station, st.reach.astype(int), strict=True))
    area_km2 = dict(zip(st.station, st.upstream_km2, strict=True))
    logger.info("%d gauges with a plausible reach mapping", len(station_reach))

    model = MGBSED(cfg, basin, hp0)
    rng = np.random.default_rng(args.seed)
    history, best = [], {"score": -np.inf}

    logger.info("stage 1: %d trials, each a full run (no cache -- these parameters "
                "change the water state)", args.n_samples)
    for i in range(args.n_samples):
        if i == 0:
            mult = dict.fromkeys(BOUNDS, 1.0)          # defaults first, as a baseline
        else:
            # log-uniform: these are multipliers, so 0.5 and 2.0 are equally far
            # from 1.0 and should be sampled equally often.
            mult = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                    for k, (lo, hi) in BOUNDS.items()}

        t0 = time.time()
        trial = model.with_parameters(hru_params=hp0.scaled(**mult))
        res = trial.run(forcing, collect_from=collect_from, check_mass_balance=False)
        s, table = score_discharge(res, obs, station_reach, area_km2)
        history.append({**mult, "score": s, "seconds": time.time() - t0})

        tag = "  (defaults)" if i == 0 else ""
        med = table.attrs.get("median_kge_log", float("nan")) if len(table) else float("nan")
        logger.info("[%2d/%d] KGE_log %+.3f (median %+.3f, %d gauges)  "
                    "wm %.2f b %.2f kbas %.2f kint %.2f  %.0fs%s",
                    i + 1, args.n_samples, s, med, len(table), mult["wm_mult"],
                    mult["b_mult"], mult["kbas_mult"], mult["kint_mult"],
                    time.time() - t0, tag)
        if s > best["score"]:
            best = {"score": s, **mult, "table": table}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / "stage1_search_history.csv", index=False)
    best["table"].to_csv(out / "stage1_best_station_metrics.csv", index=False)

    params = {k: best[k] for k in BOUNDS}
    (out / "stage1_hydrology_params.json").write_text(json.dumps(
        {"multipliers": params, "score_kge_log": best["score"],
         "window": [str(collect_from.date()), str(end.date())],
         "n_gauges": len(best["table"]),
         "note": ("area-sqrt-weighted mean KGE on log discharge; fitted on a short "
                  "window because each trial is a full hydrodynamic run")},
        indent=2))

    logger.info("best KGE_log %+.3f with %s", best["score"], params)
    t = best["table"].sort_values("area_km2", ascending=False)
    print()
    print(t[["station", "area_km2", "obs_mean", "sim_mean", "kge_log", "n"]]
          .head(15).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print()
    logger.info("apply these in stage 2 via hp.scaled(**multipliers), and REBUILD "
                "the hydrology cache -- it is invalid for new hydrology parameters")


if __name__ == "__main__":
    main()
