"""Calibrate the sediment side against IDEAM suspended-sediment observations.

Stage 1 (hydrology: Wm, b, Kbas, Kint) is NOT run here -- see the note below.
Stages implemented:

  Stage 2  MUSLE:     alpha, beta, alpha_tc, and a global C-factor multiplier
  Stage 3  Triggers:  the paper's Table 1 mechanism, thresholds fitted as
                      QUANTILES of this basin's LS2D distribution

Why this is affordable
----------------------
The vertical balance and the local-inertial routing cost ~15 min for 1,096 days
over 3,446 unit catchments, because CFL forces ~3,600 sub-steps a day. But none
of the parameters fitted here can change the water state: alpha, beta, alpha_tc,
C and the trigger thresholds all act downstream of Dsup and discharge. So the
hydrology runs ONCE into a HydrologyCache and every trial replays only the
sediment side, measured at 0.35 s against 107 s -- a 302x speedup, verified to
float32 rounding against the coupled run.

The corollary is a hard constraint: this cache is only valid while the HYDROLOGY
parameters are fixed. Touching Wm/b/Kbas/Kint/wc requires rebuilding it, because
those change Dsup. The script refuses to scale them for that reason.

Why stage 1 is skipped
----------------------
Calibrating hydrology needs observed DISCHARGE, and the DHIME download contains
only variable CM (mean daily concentration) -- no Caudal. Rather than fit
hydrology indirectly through SSC, where it is badly identified, the default
parameters are kept and justified by an independent check: the simulated runoff
coefficient is 0.40 against 0.42 implied by the published mean discharge at
Calamar. That is evidence the Xinanjiang partition is roughly right; it is NOT a
substitute for calibration, and the limitation belongs in the write-up.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("calibrate")


# ---------------------------------------------------------------------------
# observations
# ---------------------------------------------------------------------------

def load_observed_ssc(dhime_dir: str, stations: list[dict],
                      start, end) -> dict[str, pd.Series]:
    """Daily observed SSC [mg/L] per station code, restricted to the period."""
    from mgbsed.io.ideam import dhime_to_daily, load_dhime_csv

    long = load_dhime_csv(dhime_dir)
    wide = dhime_to_daily(long, variable="CM")
    wanted = {s["code"] for s in stations if s.get("role") != "excluded"}

    obs = {}
    for code in wide.columns:
        key = str(code).zfill(10)
        if key not in wanted:
            continue
        ser = wide[code].loc[start:end].dropna()
        if len(ser) >= 20:
            obs[key] = ser
    return obs


# ---------------------------------------------------------------------------
# objective
# ---------------------------------------------------------------------------

def score(result, obs: dict[str, pd.Series], station_reach: dict[str, int],
          weights: dict[str, float] | None = None) -> tuple[float, pd.DataFrame]:
    """Mean KGE over stations on log-SSC, plus a per-station metrics table.

    log space, deliberately: SSC spans three orders of magnitude and a linear
    objective is dominated by a handful of flood peaks, which makes the fit look
    good while getting ordinary days wrong by an order of magnitude.
    """
    from mgbsed.calibration.metrics import evaluate

    sim_time = pd.DatetimeIndex(result.time)
    rows, scores, wts = [], [], []
    for code, series in obs.items():
        reach = station_reach.get(code)
        if reach is None:
            continue
        sim = pd.Series(result.ssc_mg_l[:, reach], index=sim_time)
        common = series.index.intersection(sim_time)
        if len(common) < 20:
            continue
        o = series.loc[common].to_numpy(dtype=float)
        s = sim.loc[common].to_numpy(dtype=float)
        keep = np.isfinite(o) & np.isfinite(s) & (o > 0)
        if keep.sum() < 20:
            continue
        o, s = o[keep], s[keep]

        m = evaluate(o, s)
        eps = max(np.median(o) * 1e-3, 1e-6)
        kge_log = evaluate(np.log(o + eps), np.log(np.maximum(s, 0) + eps))["kge"]
        m.update(station=code, n=int(keep.sum()), kge_log=kge_log,
                 obs_mean=float(o.mean()), sim_mean=float(s.mean()))
        rows.append(m)
        scores.append(kge_log)
        wts.append((weights or {}).get(code, 1.0))

    if not rows:
        return -np.inf, pd.DataFrame()
    table = pd.DataFrame(rows)
    return float(np.average(scores, weights=wts)), table


# ---------------------------------------------------------------------------
# stage 2 -- MUSLE
# ---------------------------------------------------------------------------

def calibrate_musle(model, cache, obs, station_reach, collect_from,
                    n_samples: int, seed: int = 42):
    """Random search over alpha, beta, alpha_tc and a global C multiplier.

    Random rather than a full grid: four parameters at even 6 levels each is 1,296
    runs, and random search covers the space better per evaluation when the
    objective is dominated by one or two directions -- which it is here, since
    alpha and the C multiplier are near-collinear (MUSLE is linear in both).
    That collinearity is why both are reported and why alpha alone should not be
    read as a physical erosivity.
    """
    from mgbsed.model import musle as musle_mod

    rng = np.random.default_rng(seed)
    best = {"score": -np.inf}
    history = []

    for i in range(n_samples):
        # alpha log-uniform: it spans two orders of magnitude and the response is
        # multiplicative, so uniform sampling would waste most draws at the top.
        alpha = float(np.exp(rng.uniform(np.log(2.0), np.log(2000.0))))
        beta = float(rng.uniform(0.35, 0.85))
        alpha_tc = float(rng.uniform(0.15, 0.85))
        c_mult = float(np.exp(rng.uniform(np.log(1.0), np.log(50.0))))

        mp = musle_mod.MusleParameters(
            alpha=alpha, beta=beta,
            p_factor=model.musle_params.p_factor,
            alpha_tc=alpha_tc,
        )
        trial = model.with_parameters(
            hru_params=model.hru_params.scaled(c_musle_mult=c_mult),
            musle_params=mp,
        )
        res = trial.run_sediment(cache, collect_from=collect_from,
                                 check_mass_balance=False)
        s, table = score(res, obs, station_reach)
        history.append(dict(i=i, alpha=alpha, beta=beta, alpha_tc=alpha_tc,
                            c_mult=c_mult, score=s))
        if s > best["score"]:
            best = dict(score=s, alpha=alpha, beta=beta, alpha_tc=alpha_tc,
                        c_mult=c_mult, table=table)
            logger.info(
                "  [%3d/%d] KGE_log %+.3f  alpha %7.1f beta %.2f alpha_tc %.2f c_mult %5.1f",
                i + 1, n_samples, s, alpha, beta, alpha_tc, c_mult,
            )
    return best, pd.DataFrame(history)


# ---------------------------------------------------------------------------
# stage 3 -- triggers
# ---------------------------------------------------------------------------

def calibrate_triggers(model, cache, obs, station_reach, collect_from,
                       basin, best_musle, max_rules: int = 5):
    """Greedy forward selection of trigger rules.

    The paper fitted its Table 1 thresholds manually. This automates it, and --
    critically -- expresses the LS2D threshold as a QUANTILE of this basin's
    summed-LS2D distribution rather than an absolute number. The paper's absolute
    values (100,000-300,000) do not transfer: LS2D magnitude scales with grid
    resolution and unit-catchment size, and at our discretisation only 2.15% of
    unit catchments exceed 100,000 and none exceeds 300,000, so the mechanism was
    inert.
    """
    from mgbsed.model import musle as musle_mod

    subbasins = sorted({str(s) for s in basin.subbasin})
    p_candidates = (20.0, 40.0, 60.0, 80.0)
    ls_quantiles = (0.50, 0.75, 0.90)
    alpha_mults = (2.0, 5.0, 10.0, 20.0)

    ls = np.asarray(basin.ls2d_trigger, dtype=float)
    mp = musle_mod.MusleParameters(
        alpha=best_musle["alpha"], beta=best_musle["beta"],
        p_factor=model.musle_params.p_factor, alpha_tc=best_musle["alpha_tc"],
    )
    hp = model.hru_params.scaled(c_musle_mult=best_musle["c_mult"])

    def evaluate_rules(rules):
        trial = model.with_parameters(
            hru_params=hp, musle_params=mp,
            triggers=musle_mod.TriggerSet.from_config(
                {"triggers": {"enabled": bool(rules), "rules": rules}}
            ),
        )
        res = trial.run_sediment(cache, collect_from=collect_from,
                                 check_mass_balance=False)
        return score(res, obs, station_reach)[0]

    chosen: list[dict] = []
    current = evaluate_rules(chosen)
    logger.info("  no triggers: KGE_log %+.3f", current)

    for step in range(max_rules):
        best_add, best_gain = None, 0.0
        for sb in subbasins:
            for p in p_candidates:
                for q in ls_quantiles:
                    thr = float(np.quantile(ls, q))
                    for am in alpha_mults:
                        rule = {"subbasin": sb, "p_mm": p, "ls2d": thr,
                                "alpha_mult": am, "ls2d_quantile": q}
                        s = evaluate_rules([*chosen, rule])
                        if s - current > best_gain:
                            best_gain, best_add = s - current, rule
        if best_add is None or best_gain < 1e-3:
            logger.info("  no further rule improves the fit; stopping at %d", len(chosen))
            break
        chosen.append(best_add)
        current += best_gain
        logger.info(
            "  rule %d: %-18s p>=%.0f mm, LS2D>=%.0f (q%.2f), alpha x%.0f  -> KGE_log %+.3f",
            len(chosen), best_add["subbasin"], best_add["p_mm"],
            best_add["ls2d"], best_add["ls2d_quantile"], best_add["alpha_mult"], current,
        )
    return chosen, current


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--basin", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--forcing", default="data/processed/forcing")
    ap.add_argument("--dhime", default="data/raw/ideam/dhime")
    ap.add_argument("--out-dir", default="outputs/calibration")
    ap.add_argument("--n-musle-samples", type=int, default=250)
    ap.add_argument("--max-trigger-rules", type=int, default=5)
    ap.add_argument("--cache", default="data/processed/hydrology_cache.pkl")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    from mgbsed.config import load_config
    from mgbsed.model.simulate import MGBSED, Forcing
    from mgbsed.model.soil_water import from_config as hru_from_config

    cfg = load_config(args.config)

    with open(args.basin, "rb") as fh:
        basin = pickle.load(fh)
    hp = hru_from_config(cfg.hru_params)

    rain = pd.read_parquet(Path(args.forcing) / "precip_mm_day.parquet")
    etp = pd.read_parquet(Path(args.forcing) / "etp_mm_day.parquet")
    forcing = Forcing(time=rain.index, precip_mm=rain.values, etp_mm=etp.values)
    model = MGBSED(cfg, basin, hp)

    # -- observations ----------------------------------------------------
    import yaml

    stations = yaml.safe_load(Path(args.config).read_text())["stations"]
    obs = load_observed_ssc(args.dhime, stations, cfg.period.start, cfg.period.end)
    usable = {c: s for c, s in obs.items() if c in basin.station_reach}
    logger.info(
        "observed SSC: %d stations in the period, %d of them snapped to a reach",
        len(obs), len(usable),
    )
    for code, ser in sorted(usable.items(), key=lambda kv: -len(kv[1])):
        name = next((s["name"] for s in stations if s["code"] == code), code)
        logger.info("  %-18s %4d days, mean %6.1f mg/L", name, len(ser), ser.mean())
    if not usable:
        raise SystemExit("no observed SSC series map to a modelled reach")

    # -- hydrology cache -------------------------------------------------
    cache_path = Path(args.cache)
    if cache_path.exists():
        logger.info("reusing hydrology cache %s", cache_path)
        with cache_path.open("rb") as fh:
            cache = pickle.load(fh)
    else:
        logger.info("precomputing hydrology (~15 min; done once)")
        cache = model.precompute_hydrology(forcing)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as fh:
            pickle.dump(cache, fh, protocol=4)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    collect_from = cfg.period.start

    # -- stage 2 ---------------------------------------------------------
    logger.info("stage 2: MUSLE (alpha, beta, alpha_tc, C multiplier)")
    best, history = calibrate_musle(model, cache, usable, basin.station_reach,
                                    collect_from, args.n_musle_samples)
    history.to_csv(out / "musle_search_history.csv", index=False)
    best["table"].to_csv(out / "musle_best_station_metrics.csv", index=False)
    logger.info(
        "stage 2 best: KGE_log %+.3f  alpha %.1f  beta %.2f  alpha_tc %.2f  c_mult %.1f",
        best["score"], best["alpha"], best["beta"], best["alpha_tc"], best["c_mult"],
    )

    # -- stage 3 ---------------------------------------------------------
    logger.info("stage 3: erosion triggers (LS2D thresholds as basin quantiles)")
    rules, final = calibrate_triggers(model, cache, usable, basin.station_reach,
                                      collect_from, basin, best,
                                      args.max_trigger_rules)

    params = {
        "stage2_musle": {k: best[k] for k in ("alpha", "beta", "alpha_tc", "c_mult")},
        "stage2_score_kge_log": best["score"],
        "stage3_trigger_rules": rules,
        "stage3_score_kge_log": final,
        "notes": {
            "stage1_hydrology": "not calibrated -- no observed discharge in the "
                                "DHIME download (variable CM only). Defaults kept; "
                                "runoff coefficient 0.40 vs 0.42 implied by "
                                "published mean discharge at Calamar.",
            "alpha_c_collinearity": "alpha and c_mult are near-collinear in MUSLE; "
                                    "neither is identifiable alone from these data.",
        },
    }
    (out / "calibrated_params.json").write_text(json.dumps(params, indent=2))
    logger.info("wrote %s", out / "calibrated_params.json")


if __name__ == "__main__":
    main()
