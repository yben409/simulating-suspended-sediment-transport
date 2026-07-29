#!/usr/bin/env python
"""Train the satellite SSC retrieval on GLORIA.

This is the first model in the project that can be trained on real data, because
GLORIA is globally open and needs no permission from anyone.

What it learns
--------------
The relationship "water of this colour contains this much suspended sediment",
from ~3,000 paired field measurements of hyperspectral reflectance and lab-measured
total suspended solids. Once trained, it converts a Landsat-8 or Sentinel-2 pixel
into an SSC estimate -- which is how the simulated SSC gets an independent check
(section 3.2 and Fig. 9 of Fagundes et al. 2026).

Reference numbers from the paper, for comparison:
    in-situ validation        R = 0.83,  eps = 45%,  bias = 26%
    vs. agency data           R = 0.91,  eps = 78%

A separate model is trained per sensor, because Landsat-8 OLI has no red-edge band
and Sentinel-2 MSI does -- their band ratios are not interchangeable.

Usage
-----
    python scripts/03_train_rs_model.py
    python scripts/03_train_rs_model.py --sensor landsat8_oli --rivers-only
    python scripts/03_train_rs_model.py --no-plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mgbsed.config import load_config  # noqa: E402
from mgbsed.remote_sensing import ssc as rs  # noqa: E402
from mgbsed.utils import setup_logging  # noqa: E402


def describe_training_set(meta: pd.DataFrame, target: pd.Series) -> None:
    """Report what the model is actually learning from.

    Worth printing every time: the geographic and optical coverage of the training
    set is the honest bound on where the retrieval can be trusted, and GLORIA
    contains no Colombian data at all.
    """
    print("\n--- training set composition ---")
    print(f"  samples: {len(target)}")
    print(f"  SSC:     {target.min():.2f} - {target.max():.1f} mg/L "
          f"(median {target.median():.1f})")

    # Concentration distribution matters more than the raw range: a model trained
    # mostly on 5 mg/L lakes will be extrapolating on a 2,000 mg/L flood.
    bins = [0, 10, 50, 200, 1000, 1e9]
    labels = ["<10", "10-50", "50-200", "200-1000", ">1000"]
    dist = pd.cut(target, bins=bins, labels=labels).value_counts().sort_index()
    print("\n  SSC distribution (mg/L):")
    for label, n in dist.items():
        bar = "#" * int(40 * n / max(dist.max(), 1))
        print(f"    {label:>9}  {n:>5}  {bar}")

    if "Water_body_type" in meta.columns:
        print("\n  by water body type:")
        counts = pd.to_numeric(meta["Water_body_type"], errors="coerce").value_counts()
        for code, n in counts.sort_index().items():
            print(f"    {rs.WATER_BODY_TYPE.get(int(code), code):<16} {n:>5}")

    if "Country" in meta.columns:
        print("\n  top countries:")
        for country, n in meta["Country"].value_counts().head(8).items():
            print(f"    {str(country)[:26]:<28} {n:>5}")
        if not meta["Country"].astype(str).str.contains(
            "Colombia", case=False, na=False).any():
            print("\n  NOTE: no Colombian samples. The retrieval is transferred from")
            print("  elsewhere -- defensible (the optics are physical) but it must be")
            print("  stated. Adding local IDEAM/Landsat matchups later would fix it.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--gloria-dir", default="data/raw/remote_sensing/GLORIA_2022")
    ap.add_argument("--sensor", default=None,
                    choices=sorted(rs.SENSOR_BANDS),
                    help="train one sensor only (default: all configured)")
    ap.add_argument("--rivers-only", action="store_true",
                    help="restrict to Water_body_type=River (very few samples)")
    ap.add_argument("--ssc-max", type=float, default=None)
    ap.add_argument("--variant", default="both", choices=["both", "nir", "no-nir"],
                    help="'nir' uses 400-900nm (~790 samples); 'no-nir' uses 400-780nm "
                         "(~2300 samples); 'both' trains and compares them")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    setup_logging("INFO")
    cfg = load_config(args.config)

    gloria_dir = Path(args.gloria_dir)
    if not gloria_dir.is_absolute():
        gloria_dir = REPO / gloria_dir

    print("=" * 74)
    print("Satellite SSC retrieval -- training on GLORIA")
    print("=" * 74)

    # --- load ----------------------------------------------------------
    if args.rivers_only:
        # Overriding the module default; expect ~200 samples, which is thin.
        rs.FRESHWATER_TYPES = (4,)
        print("\nWARNING: --rivers-only leaves very few samples. Use it to check how")
        print("much the lake samples are helping, not for a production model.\n")

    # The upper wavelength limit trades sensitivity against sample size -- see the
    # note in rs.load_gloria. Train both unless told otherwise.
    variants = {"nir": (400.0, 900.0), "no-nir": (400.0, 780.0)}
    if args.variant != "both":
        variants = {args.variant: variants[args.variant]}

    loaded = {}
    for vname, wl_range in variants.items():
        print(f"\n{'-' * 74}\nloading GLORIA, variant '{vname}' ({wl_range[0]:.0f}-"
              f"{wl_range[1]:.0f} nm)\n{'-' * 74}")
        loaded[vname] = rs.load_gloria(
            gloria_dir,
            freshwater_only=True,
            ssc_min=float(cfg.get("remote_sensing.gloria.ssc_min_mg_l", 0.1)),
            ssc_max=args.ssc_max or float(
                cfg.get("remote_sensing.gloria.ssc_max_mg_l", 2000.0)),
            wavelength_range=wl_range,
        )

    first = next(iter(loaded))
    describe_training_set(loaded[first][2], loaded[first][1])

    # --- train per sensor ----------------------------------------------
    sensors = [args.sensor] if args.sensor else list(
        cfg.get("remote_sensing.sensors", ["landsat8_oli", "sentinel2_msi"])
    )
    outdir = REPO / "outputs"
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "models").mkdir(parents=True, exist_ok=True)

    rows = []
    models = {}
    for vname, (spectra, target, meta) in loaded.items():
      for sensor in sensors:
        if sensor not in rs.SENSOR_BANDS:
            print(f"\nskipping unknown sensor {sensor!r}")
            continue

        print(f"\n{'=' * 74}\n{sensor}  [variant: {vname}, n={len(target)}]\n{'=' * 74}")
        model = rs.train_ssc_model(
            spectra, target,
            sensor=sensor,
            test_size=float(cfg.get("remote_sensing.model.test_size", 0.30)),
            n_estimators=int(cfg.get("remote_sensing.model.n_estimators", 500)),
            min_samples_leaf=int(cfg.get("remote_sensing.model.min_samples_leaf", 2)),
            seed=cfg.seed,
        )
        models[f"{sensor}__{vname}"] = model

        print(f"\n  features ({len(model.features)}): {', '.join(model.features)}")
        print("\n  {:<8} {:>8} {:>10} {:>9} {:>9} {:>9} {:>9}".format(
            "split", "R_log", "R_linear", "eps %", "bias %", "MAPE %", "RMSE"))
        for name, m in (("train", model.train_metrics), ("TEST", model.test_metrics)):
            print("  {:<8} {:>8.3f} {:>10.3f} {:>9.1f} {:>9.1f} {:>9.1f} {:>9.2f}".format(
                name, m["r_log"], m["r"], m["eps_pct"], m["beta_pct"],
                m["mape_pct"], m["rmse"]))
        print("\n  R_log is the figure comparable to the paper: its scatter plots are")
        print("  log-log and R_linear is dominated by a few extreme samples.")

        t = model.test_metrics
        print(f"\n  paper reference (in-situ): R = 0.83, eps = 45%, bias = 26%")
        verdict = ("comparable to the paper" if t["r_log"] >= 0.75
                   else "below the paper -- check the band convolution and filters")
        print(f"  verdict: {verdict}")

        # Feature importance -- which part of the spectrum carries the signal.
        est = model.model
        if hasattr(est, "feature_importances_"):
            imp = pd.Series(est.feature_importances_, index=model.features)
            print("\n  feature importance:")
            for f, v in imp.sort_values(ascending=False).items():
                bar = "#" * int(40 * v / imp.max())
                print(f"    {f:<14} {v:.3f}  {bar}")

        rows.append({
            "sensor": sensor,
            "variant": vname,
            "n_samples": len(target),
            "n_features": len(model.features),
            "train_r_log": model.train_metrics["r_log"],
            "test_r_log": t["r_log"],
            "test_r_linear": t["r"],
            "test_eps_pct": t["eps_pct"],
            "test_bias_pct": t["beta_pct"],
            "test_mape_pct": t["mape_pct"],
            "test_rmse": t["rmse"],
            "ssc_min": model.ssc_range[0],
            "ssc_max": model.ssc_range[1],
        })

        # Persist the model so the imagery step can reuse it without retraining.
        import joblib

        dest = outdir / "models" / f"ssc_retrieval_{sensor}_{vname}.joblib"
        joblib.dump(model, dest)
        print(f"\n  model -> {dest.relative_to(REPO)}")

    if not rows:
        print("\nno models trained")
        return 1

    summary = pd.DataFrame(rows).set_index(["variant", "sensor"])
    summary.to_csv(outdir / "tables" / "rs_retrieval_summary.csv")
    print(f"\n{'=' * 74}\nSUMMARY\n{'=' * 74}")
    print(summary.round(3).to_string())
    print(f"\n-> {(outdir / 'tables' / 'rs_retrieval_summary.csv').relative_to(REPO)}")

    # --- optical-depth caveat ------------------------------------------
    print("\n--- what the satellite can actually see ---")
    for c in (10.0, 100.0, 1000.0):
        print("  " + rs.optical_depth_note(c))
    print("\n  The model reports a depth-integrated concentration, so this comparison")
    print("  assumes a well-mixed water column. During a flood that assumption is")
    print("  weak, and sediment is usually concentrated near the bed.")

    # --- plot -----------------------------------------------------------
    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            from sklearn.model_selection import train_test_split

            from mgbsed.viz.plots import plot_rs_comparison, save

            for key, model in models.items():
                sensor, vname = key.split("__")
                spectra, target, _ = loaded[vname]
                bands = rs.convolve_to_bands(spectra, sensor)
                feats = rs.band_ratios(bands, sensor)[model.features]
                X = feats.to_numpy(dtype=float)
                y = target.to_numpy(dtype=float)
                ok = np.isfinite(X).all(axis=1) & np.isfinite(y) & (y > 0)
                # Reproduce the same split the model was trained with.
                _, Xte, _, yte = train_test_split(
                    X[ok], y[ok],
                    test_size=float(cfg.get("remote_sensing.model.test_size", 0.30)),
                    random_state=cfg.seed,
                )
                pred = np.maximum(np.expm1(model.model.predict(Xte)), 0.0)
                fig = plot_rs_comparison(pred, yte, label=f"{sensor} [{vname}] -- held-out test")
                fig.axes[0].set_xlabel("GLORIA in-situ SSC (mg/L)")
                fig.axes[0].set_ylabel("Retrieved SSC (mg/L)")
                p = save(fig, outdir / "figures" / f"rs_retrieval_{sensor}_{vname}.png")
                print(f"\nfigure -> {p.relative_to(REPO)}")
                plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            print(f"\nplotting skipped: {exc}")

    print("\n" + "=" * 74)
    print("Next: scripts/02_survey_imagery.py to see how many 2016-2017 scenes exist")
    print("over the Magdalena. That decides whether this retrieval can be applied")
    print("quantitatively or only as a qualitative spatial check.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
