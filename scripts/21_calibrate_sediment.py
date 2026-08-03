"""Stage 2 + 3: calibrate MUSLE and the erosion triggers against observed SSC.

Runs on the SAME window as Stage 1 (2013-2014 neutral), applying the Stage 1
hydrology multipliers, so 2011 and 2015-2017 stay untouched for validation.

    Stage 2   alpha, beta, alpha_tc, and a global C-factor multiplier
    Stage 3   the paper's Table 1 triggers, thresholds as LS2D quantiles

Why this is fast where Stage 1 was slow
---------------------------------------
None of these parameters can change the water. Alpha, beta, alpha_tc, C and the
trigger thresholds all act downstream of Dsup and discharge, so the hydrology --
the vertical balance plus the local-inertial routing that costs ~25 min for this
window -- is computed ONCE into a HydrologyCache and every trial replays only the
sediment side. Measured at 0.35 s against 107 s on a smaller basin, verified
equal to the coupled run to float32 rounding.

The cache is only valid for FIXED hydrology parameters. It is keyed to the Stage 1
multipliers and the window; changing either requires rebuilding it, which the
script does automatically by comparing what is stored against what is requested.

Two known problems this stage has to move, both diagnosed earlier
----------------------------------------------------------------
* Sediment came out ~25x too low, because the C factor for the forest/wetland HRU
  group (0.0001) was inherited from the Guaiba basin and applied to WorldCover
  "tree cover" in the Colombian Andes -- coffee, plantain, degraded hillside. The
  area-weighted basin C was 0.0104, implying an erosion-proof landscape in a basin
  with among the highest sediment yields on earth. Hence the C multiplier.
* The triggers never fired: the paper's absolute LS2D thresholds (100,000-300,000)
  sit above almost the entire distribution here (median 9,037, max 344,390), so
  only ~2% of reaches could ever exceed the first and none the second. Stage 3
  therefore fits thresholds as QUANTILES of this basin's own LS2D.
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

logger = logging.getLogger("stage2")

CACHE_META = "hydrology_cache_meta.json"


def load_observed_ssc(daily: Path, stations: Path, start, end, min_days: int,
                      only_validated: bool = False):
    """(wide SSC frame, {station: reach}) for stations usable in the window."""
    st = pd.read_csv(stations, dtype={"station": str})
    st["station"] = st.station.str.zfill(10)
    st = st[st.plausible]
    if only_validated:
        st = st[st.mapping == "discharge_validated"]

    wide = pd.read_parquet(daily)
    wide.columns = [str(c).zfill(10) for c in wide.columns]
    wide = wide.loc[(wide.index >= pd.Timestamp(start)) & (wide.index <= pd.Timestamp(end))]

    usable = [s for s in st.station if s in wide.columns
              and wide[s].notna().sum() >= min_days]
    logger.info("SSC targets: %d stations with >= %d days in %s..%s (%s)",
                len(usable), min_days, start, end,
                "discharge-validated only" if only_validated else "all plausible mappings")
    return wide[usable], dict(zip(st.station, st.reach.astype(int), strict=True))


def score_ssc(result, obs: pd.DataFrame, station_reach: dict[str, int]):
    """Median KGE on log-SSC, plus a per-station table.

    Median for the same reason as Stage 1: KGE is unbounded below, and a couple of
    stations the model cannot reach would otherwise decide the search.

    Log space because SSC spans three orders of magnitude and a linear objective
    is decided almost entirely by a handful of flood peaks -- which is how a model
    can score well while being an order of magnitude wrong on ordinary days.
    """
    from mgbsed.calibration.metrics import evaluate, kge

    sim_time = pd.DatetimeIndex(result.time)
    rows, scores = [], []
    for code in obs.columns:
        reach = station_reach.get(code)
        if reach is None:
            continue
        o_all = obs[code].dropna()
        common = o_all.index.intersection(sim_time)
        if len(common) < 20:
            continue
        o = o_all.loc[common].to_numpy(float)
        s = pd.Series(result.ssc_mg_l[:, reach], index=sim_time).loc[common].to_numpy(float)
        keep = np.isfinite(o) & np.isfinite(s) & (o > 0)
        if keep.sum() < 20:
            continue
        o, s = o[keep], s[keep]

        eps = max(np.median(o) * 1e-3, 1e-6)
        lo, ls = np.log(o + eps), np.log(np.maximum(s, 0) + eps)
        m = evaluate(o, s)
        _, r_c, beta_c, gamma_c = kge(lo, ls, decompose=True)
        m.update(station=code, n=int(keep.sum()), kge_log=float(evaluate(lo, ls)["kge"]),
                 kge_r=float(r_c), kge_beta=float(beta_c), kge_gamma=float(gamma_c),
                 obs_mean=float(o.mean()), sim_mean=float(s.mean()),
                 ratio=float(s.mean() / max(o.mean(), 1e-9)))
        rows.append(m)
        scores.append(m["kge_log"])

    if not rows:
        return -np.inf, pd.DataFrame()
    table = pd.DataFrame(rows)
    return float(np.median(scores)), table


def get_cache(model, forcing, cache_path: Path, meta: dict):
    """Load the hydrology cache if it matches, otherwise rebuild it.

    Keyed on the Stage 1 multipliers, the window and the reach count. Reusing a
    cache built with different hydrology would silently score sediment against the
    wrong water, so the check is on content rather than on the file existing.
    """
    meta_path = cache_path.with_name(CACHE_META)
    if cache_path.exists() and meta_path.exists():
        stored = json.loads(meta_path.read_text())
        if stored == meta:
            logger.info("reusing hydrology cache (matches %s)", meta)
            with cache_path.open("rb") as fh:
                return pickle.load(fh)
        logger.info("cache exists but was built for %s; rebuilding", stored)

    logger.info("precomputing hydrology -- one full run, ~25 min for this window")
    t0 = time.time()
    cache = model.precompute_hydrology(forcing)
    logger.info("cached in %.0f s (%.0f MB)", time.time() - t0, cache.nbytes() / 1e6)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(cache, fh, protocol=4)
    meta_path.write_text(json.dumps(meta))
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--basin", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--forcing", default="data/processed/forcing")
    ap.add_argument("--observed", default="data/processed/observed_ssc_daily.parquet")
    ap.add_argument("--stations", default="data/processed/observed_ssc_stations.csv")
    ap.add_argument("--stage1", default="outputs/calibration/stage1_hydrology_params.json")
    ap.add_argument("--cache", default="data/processed/hydrology_cache.pkl")
    ap.add_argument("--out-dir", default="outputs/calibration")
    ap.add_argument("--years", nargs=2, default=["2013-01-01", "2014-12-31"])
    ap.add_argument("--warmup-days", type=int, default=365)
    ap.add_argument("--min-days", type=int, default=30)
    ap.add_argument("--n-musle", type=int, default=400)
    ap.add_argument("--max-trigger-rules", type=int, default=4)
    ap.add_argument("--only-validated-stations", action="store_true",
                    help="use only stations whose reach came from the discharge check")
    ap.add_argument("--skip-triggers", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    from mgbsed.config import load_config
    from mgbsed.model import musle as musle_mod
    from mgbsed.model.simulate import MGBSED, Forcing
    from mgbsed.model.soil_water import from_config as hru_from_config

    cfg = load_config(args.config)
    with open(args.basin, "rb") as fh:
        basin = pickle.load(fh)

    stage1 = json.loads(Path(args.stage1).read_text())
    mults = stage1["multipliers"]
    logger.info("Stage 1 hydrology applied: %s (its median KGE was %+.3f)",
                {k: round(v, 3) for k, v in mults.items()}, stage1["score_kge_log"])
    hp_hydro = hru_from_config(cfg.hru_params).scaled(**mults)

    rain = pd.read_parquet(Path(args.forcing) / "precip_mm_day.parquet")
    etp = pd.read_parquet(Path(args.forcing) / "etp_mm_day.parquet")
    start = pd.Timestamp(args.years[0]) - pd.Timedelta(days=args.warmup_days)
    end = pd.Timestamp(args.years[1])
    sel = (rain.index >= start) & (rain.index <= end)
    rain, etp = rain.loc[sel], etp.loc[sel]
    collect_from = pd.Timestamp(args.years[0])
    forcing = Forcing(time=rain.index, precip_mm=rain.values, etp_mm=etp.values)
    logger.info("window %s .. %s (%d days, %d warm-up)",
                rain.index[0].date(), rain.index[-1].date(), len(rain), args.warmup_days)

    obs, station_reach = load_observed_ssc(
        Path(args.observed), Path(args.stations), collect_from, end,
        args.min_days, args.only_validated_stations)
    if obs.empty:
        raise SystemExit("no usable SSC stations in this window")

    model = MGBSED(cfg, basin, hp_hydro)
    cache = get_cache(model, forcing, Path(args.cache), {
        "multipliers": {k: round(float(v), 6) for k, v in mults.items()},
        "window": [str(rain.index[0].date()), str(rain.index[-1].date())],
        "n_reaches": int(len(basin.network.ids)),
    })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---------------- Stage 2: MUSLE -------------------------------------
    logger.info("stage 2: %d MUSLE trials (alpha, beta, alpha_tc, C multiplier)",
                args.n_musle)
    history, best = [], {"score": -np.inf}
    t_start = time.time()
    for i in range(args.n_musle):
        if i == 0:
            alpha, beta, a_tc, c_mult = 11.8, 0.56, 0.5, 1.0   # Williams defaults
        else:
            # alpha and c_mult log-uniform: MUSLE is linear in both, so they span
            # orders of magnitude and are near-collinear. Neither is identifiable
            # alone from these data -- report both, read neither as physical.
            alpha = float(np.exp(rng.uniform(np.log(0.02), np.log(200.0))))
            beta = float(rng.uniform(0.25, 0.85))
            a_tc = float(rng.uniform(0.15, 0.85))
            c_mult = float(np.exp(rng.uniform(np.log(0.02), np.log(20.0))))

        mp = musle_mod.MusleParameters(alpha=alpha, beta=beta,
                                       p_factor=model.musle_params.p_factor,
                                       alpha_tc=a_tc)
        trial = model.with_parameters(hru_params=hp_hydro.scaled(c_musle_mult=c_mult),
                                      musle_params=mp)
        res = trial.run_sediment(cache, collect_from=collect_from,
                                 check_mass_balance=False)
        s, table = score_ssc(res, obs, station_reach)
        history.append(dict(i=i, alpha=alpha, beta=beta, alpha_tc=a_tc,
                            c_mult=c_mult, median_kge_log=s, n=len(table)))
        if s > best["score"]:
            best = dict(score=s, alpha=alpha, beta=beta, alpha_tc=a_tc,
                        c_mult=c_mult, table=table)
            logger.info("  [%3d/%d] median %+.3f  alpha %7.1f beta %.2f a_tc %.2f "
                        "c_mult %5.1f  (%d stations)",
                        i + 1, args.n_musle, s, alpha, beta, a_tc, c_mult, len(table))
        if (i + 1) % 50 == 0:
            pd.DataFrame(history).to_csv(out / "stage2_search_history.csv", index=False)
    pd.DataFrame(history).to_csv(out / "stage2_search_history.csv", index=False)
    best["table"].to_csv(out / "stage2_best_station_metrics.csv", index=False)
    logger.info("stage 2 done in %.0f s: median KGE_log %+.3f  "
                "alpha %.1f beta %.2f alpha_tc %.2f c_mult %.1f",
                time.time() - t_start, best["score"], best["alpha"], best["beta"],
                best["alpha_tc"], best["c_mult"])

    # ---------------- Stage 3: triggers ----------------------------------
    rules: list[dict] = []
    final = best["score"]
    if not args.skip_triggers:
        logger.info("stage 3: greedy trigger search (LS2D thresholds as quantiles)")
        mp = musle_mod.MusleParameters(alpha=best["alpha"], beta=best["beta"],
                                       p_factor=model.musle_params.p_factor,
                                       alpha_tc=best["alpha_tc"])
        hp_best = hp_hydro.scaled(c_musle_mult=best["c_mult"])
        ls = np.asarray(basin.ls2d_trigger, dtype=float)
        subbasins = sorted({str(x) for x in basin.subbasin})

        def evaluate_rules(rs):
            trial = model.with_parameters(
                hru_params=hp_best, musle_params=mp,
                triggers=musle_mod.TriggerSet.from_config(
                    {"triggers": {"enabled": bool(rs), "rules": rs}}),
            )
            r = trial.run_sediment(cache, collect_from=collect_from,
                                   check_mass_balance=False)
            return score_ssc(r, obs, station_reach)[0]

        current = evaluate_rules([])
        logger.info("  no triggers: median %+.3f", current)
        for step in range(args.max_trigger_rules):
            add, gain = None, 0.0
            for sb in subbasins:
                for p_mm in (20.0, 40.0, 60.0, 80.0):
                    for q in (0.50, 0.75, 0.90, 0.97):
                        thr = float(np.quantile(ls, q))
                        for am in (2.0, 5.0, 10.0, 20.0):
                            cand = {"subbasin": sb, "p_mm": p_mm, "ls2d": thr,
                                    "alpha_mult": am, "ls2d_quantile": q}
                            sc = evaluate_rules([*rules, cand])
                            if sc - current > gain:
                                gain, add = sc - current, cand
            if add is None or gain < 1e-3:
                logger.info("  no further rule helps; stopping at %d rule(s)", len(rules))
                break
            rules.append(add)
            current += gain
            logger.info("  rule %d: %-18s p>=%.0f mm, LS2D>=%.0f (q%.2f), alpha x%.0f "
                        "-> median %+.3f", len(rules), add["subbasin"], add["p_mm"],
                        add["ls2d"], add["ls2d_quantile"], add["alpha_mult"], current)
        final = current

    params = {
        "stage1_hydrology": mults,
        "stage2_musle": {k: best[k] for k in ("alpha", "beta", "alpha_tc", "c_mult")},
        "stage2_median_kge_log": best["score"],
        "stage3_trigger_rules": rules,
        "final_median_kge_log": final,
        "window": [str(collect_from.date()), str(end.date())],
        "n_stations": int(len(best["table"])),
        "notes": {
            "alpha_c_collinearity": "MUSLE is linear in both alpha and the C "
                                    "multiplier; only their product is identifiable "
                                    "from these data.",
            "held_out": "2011 (La Nina) and 2015-2017 (El Nino) were not used.",
        },
    }
    (out / "stage2_sediment_params.json").write_text(json.dumps(params, indent=2))

    t = best["table"].sort_values("obs_mean", ascending=False)
    print()
    print(t[["station", "n", "obs_mean", "sim_mean", "ratio", "kge_log",
             "kge_r", "kge_beta"]].head(20)
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print()
    print(f"median simulated/observed SSC ratio: {t.ratio.median():.2f}  "
          f"(1.00 is unbiased; the uncalibrated model was ~0.04)")
    print()
    logger.info("wrote %s", out / "stage2_sediment_params.json")


if __name__ == "__main__":
    main()
