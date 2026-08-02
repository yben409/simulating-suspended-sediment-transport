"""Parse the 17 IDEAM discharge CSVs into a daily wide table for Stage 1.

Stage 1 of calibration -- the hydrological parameters Wm, b, Kbas, Kint -- has
never run, because nothing read these files. They are the only observational
constraint on how rainfall is partitioned between surface runoff, interflow and
baseflow, and that partition is what MUSLE consumes: erosion is driven by Dsup
alone, so total discharge being right does not make the sediment right.

Writes:
    data/processed/observed_q_daily.parquet   date x station, m3/s
    data/processed/observed_q_stations.csv    which stations map to which reach

Only stations that snap to a modelled reach are kept, and each is checked against
the reach's drainage area: specific discharge outside 1-200 L/s/km2 is flagged.
The Magdalena runs 20-40 L/s/km2, so a value far outside that means the gauge
snapped to the wrong watercourse -- which produces a perfectly plausible
hydrograph of a different river, and is invisible without the check.
"""
from __future__ import annotations

import argparse
import glob
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("discharge")

# Specific discharge sanity band, litres per second per km2.
# 1-200 was too permissive at the wide end that matters. Station 0029037080 sits
# beside Calamar, is mapped to the same 248,389 km2 outlet reach, but measures
# 512 m3/s -- 2.1 L/s/km2 against a basin norm of 32. It is a side channel or a
# rating error, not the Magdalena. It passed the old band and then, because the
# objective weights by sqrt(area), became the second-heaviest gauge in the whole
# calibration while being unmatchable by construction: it alone pulled the
# aggregate KGE from about +0.4 to -0.1.
Q_SPEC_MIN, Q_SPEC_MAX = 5.0, 150.0


def load_raw(discharge_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(discharge_dir) / "*.csv")))
    if not files:
        raise FileNotFoundError(f"no discharge CSVs in {discharge_dir}")

    frames = []
    for f in files:
        d = pd.read_csv(f, dtype={"CodigoEstacion": str})
        d["source_file"] = Path(f).name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    units = set(df.Unidad.dropna().unique())
    if units - {"m^3/s"}:
        raise ValueError(f"unexpected discharge units {units}; expected only m^3/s")
    params = set(df.Parametro.dropna().unique())
    if params - {"Caudal medio diario"}:
        logger.warning("mixed parameters present: %s", params)

    out = pd.DataFrame({
        "station": df.CodigoEstacion.astype(str).str.zfill(10),
        "date": pd.to_datetime(df.Fecha, errors="coerce").dt.floor("D"),
        "q_m3s": pd.to_numeric(df.Valor, errors="coerce"),
        "approval": df.NivelAprobacion,
    }).dropna(subset=["date", "q_m3s"])

    neg = int((out.q_m3s < 0).sum())
    if neg:
        logger.warning("%d negative discharge values dropped", neg)
        out = out[out.q_m3s >= 0]

    before = len(out)
    out = out.groupby(["station", "date"], as_index=False).q_m3s.mean()
    if before != len(out):
        logger.info("collapsed %d duplicate station-days", before - len(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--discharge-dir", default="data/raw/ideam/discharge")
    ap.add_argument("--basin", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--coords",
                    default="data_Final/06_discharge/processed/stations_discharge_coords.csv")
    ap.add_argument("--catalog", default="data/raw/ideam/ideam_catalog_magdalena_cauca.csv")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--start", default="2008-01-01")
    ap.add_argument("--end", default="2018-12-31")
    ap.add_argument("--min-days", type=int, default=365)
    ap.add_argument("--candidates", type=int, default=40,
                    help="nearest reaches considered before picking on area match")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    from mgbsed.preprocess.terrain import snap_stations_to_reaches

    long = load_raw(args.discharge_dir)
    long = long[(long.date >= pd.Timestamp(args.start)) & (long.date <= pd.Timestamp(args.end))]
    logger.info("%s records, %d stations, %s .. %s", f"{len(long):,}",
                long.station.nunique(), long.date.min().date(), long.date.max().date())

    counts = long.groupby("station").size()
    keep = counts[counts >= args.min_days].index
    logger.info("%d stations have >= %d days (dropped %d)",
                len(keep), args.min_days, counts.size - len(keep))
    long = long[long.station.isin(keep)]

    # Coordinates: prefer the collaborator's cleaned file, fall back to the catalogue.
    coords = pd.read_csv(args.coords, dtype={"code": str})
    coords["code"] = coords.code.str.zfill(10)
    lut = dict(zip(coords.code, zip(coords.lon, coords.lat), strict=True))
    cat = pd.read_csv(args.catalog, dtype=str)
    cat["code"] = cat.codigo.str.zfill(10)
    for _, r in cat.iterrows():
        if r.code not in lut:
            try:
                lut[r.code] = (float(r.lon), float(r.lat))
            except (TypeError, ValueError):
                pass

    have = [s for s in keep if s in lut]
    logger.info("%d of %d stations have coordinates", len(have), len(keep))

    with open(args.basin, "rb") as fh:
        basin = pickle.load(fh)

    # Snapping by nearest centroid alone is not enough: a 7,900-reach network has
    # many small catchments near a big river, so a main-stem gauge routinely lands
    # in a headwater beside it. That produced Irra at 238 km2 carrying 793 m3/s --
    # 3,300 L/s/km2, physically impossible.
    #
    # Instead, use the discharge to say which reach it must be. Specific discharge
    # in this basin is tightly clustered, so mean_q implies a drainage area:
    #     area ~ 1000 * mean_q / q_spec_typical
    # Among the k nearest reaches, take the one whose upstream area best matches,
    # in log space. q_spec_typical is the median over stations that already agree
    # with their nearest reach -- measured here, not assumed.
    from scipy.spatial import cKDTree

    tree = cKDTree(np.c_[basin.centroid_lon, basin.centroid_lat])
    lon = np.array([lut[s][0] for s in have])
    lat = np.array([lut[s][1] for s in have])
    up_all = basin.network.upstream_area_m2 / 1e6
    mean_q = long.groupby("station").q_m3s.mean().reindex(have).to_numpy()

    _, nearest = tree.query(np.c_[lon, lat])
    q_spec0 = 1000.0 * mean_q / np.maximum(up_all[nearest], 1e-9)
    trusted = (q_spec0 >= Q_SPEC_MIN) & (q_spec0 <= Q_SPEC_MAX)
    q_spec_typ = float(np.median(q_spec0[trusted])) if trusted.any() else 30.0
    logger.info("typical specific discharge from %d agreeing stations: %.1f L/s/km2",
                int(trusted.sum()), q_spec_typ)

    k = min(args.candidates, len(up_all))
    _, cand = tree.query(np.c_[lon, lat], k=k)
    want_area = 1000.0 * mean_q / q_spec_typ
    cand_area = up_all[cand]                                   # (n_st, k)
    score = np.abs(np.log(np.maximum(cand_area, 1e-9) / want_area[:, None]))
    reach = cand[np.arange(len(have)), np.argmin(score, axis=1)]

    moved = int((reach != nearest).sum())
    logger.info("re-snapped %d of %d stations from nearest to best-area match",
                moved, len(have))

    area_km2 = up_all[reach]
    q_spec = 1000.0 * mean_q / np.maximum(area_km2, 1e-9)     # L/s/km2

    ok = (q_spec >= Q_SPEC_MIN) & (q_spec <= Q_SPEC_MAX)
    st = pd.DataFrame({
        "station": have, "lon": lon, "lat": lat, "reach": reach,
        "upstream_km2": area_km2, "mean_q_m3s": mean_q,
        "q_spec_l_s_km2": q_spec, "plausible": ok,
        "n_days": [int((long.station == s).sum()) for s in have],
    }).sort_values("upstream_km2", ascending=False)

    logger.info("%d of %d stations pass the specific-discharge check (%.0f-%.0f L/s/km2)",
                int(ok.sum()), len(ok), Q_SPEC_MIN, Q_SPEC_MAX)
    bad = st[~st.plausible]
    if len(bad):
        logger.warning("implausible -- likely snapped to the wrong reach:")
        for _, r in bad.head(12).iterrows():
            logger.warning("  %s  %8.0f km2  %8.1f m3/s  %8.1f L/s/km2",
                           r.station, r.upstream_km2, r.mean_q_m3s, r.q_spec_l_s_km2)

    wide = long.pivot_table(index="date", columns="station", values="q_m3s", aggfunc="mean")
    wide = wide.reindex(pd.date_range(args.start, args.end, freq="D"))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out / "observed_q_daily.parquet")
    st.to_csv(out / "observed_q_stations.csv", index=False)

    logger.info("wrote %s (%d days x %d stations)",
                out / "observed_q_daily.parquet", *wide.shape)
    print()
    print(st[st.plausible].head(20).to_string(
        index=False, float_format=lambda v: f"{v:,.1f}"))


if __name__ == "__main__":
    main()
