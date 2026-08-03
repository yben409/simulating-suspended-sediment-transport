"""Stage 1 (FAST): same calibration, linear-reservoir routing instead of hydrodynamic.

Identical to scripts/18_calibrate_hydrology.py except that the local-inertial
solver is swapped for LinearReservoirRouter. That removes the Courant condition
and therefore the ~920 sub-steps per day, cutting a trial from ~25 minutes to
under a minute -- so hundreds of trials become affordable where 16 were not.

Read the trade-off in LinearReservoirRouter's docstring before trusting a number
from here: it cannot represent backwater, floodplain attenuation or flow
reversal, so it will under-attenuate peaks and be worst in the low-gradient lower
Magdalena. Treat its output as a MAP OF THE PARAMETER SPACE, then re-run the
winning parameters through script 18 to get a defensible score. A parameter set
that is best under fast routing is not automatically best under hydrodynamic
routing, because the two distribute storage differently.

Writes to a separate --out-dir so it cannot overwrite script 18's results.

(Original header follows.)

Stage 1: calibrate the hydrological parameters against observed discharge.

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
MEDIAN KGE over gauges, on log-discharge.

Log space because discharge spans four orders of magnitude; a linear objective
would be decided almost entirely by Calamar.

The median, not an area-weighted mean, because the weighted version demonstrably
optimised the wrong thing. Over 16 trials it ranked them almost exactly opposite
to the median: the trial fitting the typical gauge best (median +0.323) scored
worst on the weighted objective (-2.548), while the best weighted trial (+0.019)
had a median of -0.054. KGE is unbounded below, so a handful of very large gauges
that the model cannot match -- lower-basin stations in the braided Depresion
Momposina, which a single-thread D8 network cannot represent regardless of
parameters -- pulled the weighted mean around while 89 well-fitted gauges had no
say. Those trials also wanted kbas 2-4.5 (fast groundwater drainage) against
0.2-1.0 for everything else, so following the weighted score would have degraded
the whole network to chase reaches that are structurally unfittable.

The weighted mean is still reported alongside, as a diagnostic.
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

logger = logging.getLogger("stage1fast")

# Narrowed from the first 16-trial random sweep over wm/b (0.5-2.0) and
# kbas/kint (0.2-5.0). Every trial with a median above +0.27 had kbas < 1.0 and
# kint < 0.6; the fast-drainage corner only ever helped the unfittable
# lower-basin gauges. Searching the whole original box again would spend most
# trials in a region already shown to be worse.
BOUNDS = {
    "wm_mult": (0.8, 1.8),
    "b_mult": (0.8, 4.0),   # 1.7 was hit repeatedly -- the ceiling was binding
    "kbas_mult": (0.20, 1.20),
    "kint_mult": (0.15, 0.80),
}


def score_discharge(result, obs: pd.DataFrame, station_reach: dict[str, int],
                    area_km2: dict[str, float]) -> tuple[float, pd.DataFrame]:
    from mgbsed.calibration.metrics import evaluate, kge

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
        lo, ls = np.log(o + eps), np.log(np.maximum(s, 0) + eps)
        kge_log = evaluate(lo, ls)["kge"]
        # Decompose so the failure mode is visible per station rather than hidden
        # in one number: r is timing, beta is volume, gamma is flashiness. Each
        # points at a different fix -- rainfall timing, water balance, or storage.
        _, r_c, beta_c, gamma_c = kge(lo, ls, decompose=True)
        m.update(station=code, n=int(keep.sum()), kge_log=kge_log,
                 kge_r=float(r_c), kge_beta=float(beta_c), kge_gamma=float(gamma_c),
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
    ap.add_argument("--out-dir", default="outputs/calibration_fast")
    ap.add_argument("--k-mult", type=float, default=1.0,
                    help="scales the reservoir residence time K = length/celerity")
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
    if sel.sum() < 120:
        raise SystemExit(
            f"only {sel.sum()} forcing days in {start.date()}..{end.date()} -- "
            "build the forcing for this window first (120 days is the floor: below "
            "that a trial cannot see a full wet-dry cycle and the score is noise)"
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
    # Swap the router. MGBSED builds a LocalInertialRouter in __init__; replacing
    # the attribute is enough because the daily loop only calls router.advance(),
    # and LinearReservoirRouter matches that signature and return keys.
    from mgbsed.model.routing import LinearReservoirRouter

    model.router = LinearReservoirRouter(basin.network, k_mult=args.k_mult)
    logger.info("routing: LINEAR RESERVOIR (k_mult=%.2f) -- fast, not hydrodynamic; "
                "K median %.0f s (%.1f h)", args.k_mult,
                float(np.median(model.router.k_s)),
                float(np.median(model.router.k_s)) / 3600)
    rng = np.random.default_rng(args.seed)
    history, best = [], {"score": -np.inf}

    logger.info("stage 1 FAST: %d trials, linear-reservoir routing", args.n_samples)
    for i in range(args.n_samples):
        # Two phases. Pure random search wastes most of a small budget: with 4
        # parameters, 16 draws sample each axis only twice. So spend the first
        # ~60% exploring, then shrink around the leader and refine -- the same
        # idea as DDS, and much better than 16 independent guesses.
        n_explore = max(3, int(0.6 * args.n_samples))
        if i == 0:
            mult = dict.fromkeys(BOUNDS, 1.0)          # defaults, as a baseline
        elif i == 1:
            # Best of the first 16-trial sweep (median +0.323): re-run as an
            # anchor so this search is comparable with what came before.
            mult = {"wm_mult": 1.29, "b_mult": 0.61, "kbas_mult": 0.38,
                    "kint_mult": 0.20}
        elif i < n_explore:
            # log-uniform: these are multipliers, so 0.5 and 2.0 are equally far
            # from 1.0 and should be sampled equally often.
            mult = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                    for k, (lo, hi) in BOUNDS.items()}
        else:
            # Refine: perturb the leader by a shrinking log-space step.
            frac = (i - n_explore + 1) / max(args.n_samples - n_explore, 1)
            sigma = 0.30 * (1.0 - 0.7 * frac)
            mult = {}
            for k, (lo, hi) in BOUNDS.items():
                v = best[k] * float(np.exp(rng.normal(0.0, sigma)))
                mult[k] = float(np.clip(v, lo, hi))

        t0 = time.time()
        trial = model.with_parameters(hru_params=hp0.scaled(**mult))
        res = trial.run(forcing, collect_from=collect_from, check_mass_balance=False)
        weighted, table = score_discharge(res, obs, station_reach, area_km2)
        s = table.attrs.get("median_kge_log", -np.inf) if len(table) else -np.inf
        history.append({**mult, "score": s, "weighted": weighted,
                        "n_gauges": len(table), "seconds": time.time() - t0})

        tag = "  (defaults)" if i == 0 else ""
        star = "  <-- best" if s > best["score"] else ""
        logger.info("[%2d/%d] median %+.3f (weighted %+.3f, %d gauges)  "
                    "wm %.2f b %.2f kbas %.2f kint %.2f  %.0fs%s%s",
                    i + 1, args.n_samples, s, weighted, len(table), mult["wm_mult"],
                    mult["b_mult"], mult["kbas_mult"], mult["kint_mult"],
                    time.time() - t0, tag, star)
        # Write incrementally: a 10-hour search must not lose everything to a
        # Ctrl-C, which is exactly what happened to the first attempt.
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(
            Path(args.out_dir) / "stage1_search_history.csv", index=False)
        if s > best["score"]:
            best = {"score": s, **mult, "table": table}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / "stage1_search_history.csv", index=False)
    best["table"].to_csv(out / "stage1_best_station_metrics.csv", index=False)

    params = {k: best[k] for k in BOUNDS}
    (out / "stage1_hydrology_params.json").write_text(json.dumps(
        {"multipliers": params, "score_kge_log": best["score"],
         "routing": "linear_reservoir (NOT hydrodynamic) -- confirm with script 18",
         "window": [str(collect_from.date()), str(end.date())],
         "n_gauges": len(best["table"]),
         "note": ("area-sqrt-weighted mean KGE on log discharge; fitted on a short "
                  "window because each trial is a full hydrodynamic run")},
        indent=2))

    logger.info("best median KGE_log %+.3f with %s", best["score"], params)
    t = best["table"].sort_values("area_km2", ascending=False)
    print()
    print(t[["station", "area_km2", "obs_mean", "sim_mean", "kge_log",
             "kge_r", "kge_beta", "kge_gamma", "n"]]
          .head(18).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print()
    # Which KGE component is limiting, basin-wide. r near 1 with beta off means a
    # water-balance problem; r low means timing; gamma off means storage.
    print("KGE components across %d gauges (1.0 is perfect for each):" % len(t))
    for c, what in [("kge_r", "correlation (timing)"),
                    ("kge_beta", "beta (volume bias)"),
                    ("kge_gamma", "gamma (variability)")]:
        print(f"   {what:24} median {t[c].median():5.2f}   "
              f"IQR {t[c].quantile(.25):5.2f}-{t[c].quantile(.75):5.2f}")
    print()
    logger.info("these came from LINEAR-RESERVOIR routing. Re-run the winner through "
                "scripts/18_calibrate_hydrology.py --n-samples 1 with these "
                "multipliers before reporting the score.")


if __name__ == "__main__":
    main()
