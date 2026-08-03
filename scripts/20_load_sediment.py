"""Map the IDEAM suspended-sediment stations onto model reaches, for Stage 2.

The config lists 19 stations, but the DHIME archive holds SSC at 71 -- and only
one of those 19 has SSC in 2013-2014. Calibrating MUSLE against the config list
would fit a 249,000 km2 basin to a single gauge, so every station with data has
to be mapped.

Mapping is done two ways, in order of trust:

1. **Reuse the discharge mapping** where the station also gauges discharge (29 of
   71). Those reaches were validated against specific discharge -- 5-150 L/s/km2
   -- so the assignment is already known to land on the right watercourse.
2. **Nearest reach centroid** otherwise, then filtered by a *sediment* plausibility
   check rather than a hydrological one: the ratio of observed SSC to simulated is
   not available yet, so instead reject stations whose assigned reach is
   implausibly small for a gauged river (< 20 km2), and flag any whose nearest
   centroid is more than 15 km away.

Route 2 is genuinely weaker than route 1, and the output marks which route each
station took (``mapping`` column) so Stage 2 can weight or exclude them and the
write-up can state how many targets are second-class.

Writes:
    data/processed/observed_ssc_daily.parquet    date x station, mg/L
    data/processed/observed_ssc_stations.csv     station -> reach, with provenance
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("sediment")

# Physical ceiling on suspended-sediment concentration. Hyperconcentrated flows
# reach ~40-100 g/L before behaving as debris flows, so 60,000 mg/L is generous
# for a river gauge. The archive contains one record of 1.97e8 mg/L -- 197 kg per
# litre -- at station 0024037040 on 2018-05-19, four orders of magnitude above the
# next highest value (15,901 mg/L, which is plausible). One such point is enough
# to dominate a least-squares or KGE objective on its own, so it is removed rather
# than trusted.
MAX_SSC_MG_L = 60_000.0

MIN_REACH_AREA_KM2 = 20.0
MAX_SNAP_KM = 15.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dhime", default="data/raw/ideam/dhime")
    ap.add_argument("--basin", default="data/processed/basin_magdalena.pkl")
    ap.add_argument("--q-stations", default="data/processed/observed_q_stations.csv")
    ap.add_argument("--catalog", default="data/raw/ideam/ideam_catalog_magdalena_cauca.csv")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--start", default="2009-01-01")
    ap.add_argument("--end", default="2018-12-31")
    ap.add_argument("--min-days", type=int, default=30)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    from scipy.spatial import cKDTree

    from mgbsed.io.ideam import load_dhime_csv

    long = load_dhime_csv(args.dhime)
    long = long[long.variable == "CM"].copy()
    ssc = pd.DataFrame({
        "station": long.station.astype(str).str.zfill(10),
        "date": pd.to_datetime(long.datetime).dt.floor("D"),
        "ssc_mg_l": pd.to_numeric(long.value, errors="coerce"),
    }).dropna()
    ssc = ssc[(ssc.date >= pd.Timestamp(args.start)) & (ssc.date <= pd.Timestamp(args.end))]
    n_high = int((ssc.ssc_mg_l > MAX_SSC_MG_L).sum())
    if n_high:
        worst = ssc.loc[ssc.ssc_mg_l.idxmax()]
        logger.warning(
            "dropping %d value(s) above %.0f mg/L as physically impossible; "
            "worst was %.3g mg/L at station %s on %s",
            n_high, MAX_SSC_MG_L, worst.ssc_mg_l, worst.station, worst.date.date(),
        )
    ssc = ssc[(ssc.ssc_mg_l > 0) & (ssc.ssc_mg_l <= MAX_SSC_MG_L)]
    before = len(ssc)
    ssc = ssc.groupby(["station", "date"], as_index=False).ssc_mg_l.mean()
    if before != len(ssc):
        logger.info("collapsed %d duplicate station-days", before - len(ssc))

    counts = ssc.groupby("station").size()
    keep = counts[counts >= args.min_days].index
    ssc = ssc[ssc.station.isin(keep)]
    logger.info("%s records, %d stations with >= %d days, %s .. %s",
                f"{len(ssc):,}", len(keep), args.min_days,
                ssc.date.min().date(), ssc.date.max().date())

    with open(args.basin, "rb") as fh:
        basin = pickle.load(fh)
    up_km2 = basin.network.upstream_area_m2 / 1e6

    # -- route 1: inherit the validated discharge mapping ------------------
    q = pd.read_csv(args.q_stations, dtype={"station": str})
    q["station"] = q.station.str.zfill(10)
    q = q[q.plausible]
    from_q = dict(zip(q.station, q.reach.astype(int), strict=True))

    # -- coordinates for everyone -----------------------------------------
    cat = pd.read_csv(args.catalog, dtype=str)
    cat["code"] = cat.codigo.str.zfill(10)
    cat["lon"] = pd.to_numeric(cat.lon, errors="coerce")
    cat["lat"] = pd.to_numeric(cat.lat, errors="coerce")
    xy = cat.dropna(subset=["lon", "lat"]).drop_duplicates("code").set_index("code")

    tree = cKDTree(np.c_[basin.centroid_lon, basin.centroid_lat])
    rows = []
    for code in sorted(keep):
        if code not in xy.index:
            logger.warning("%s has no coordinates; skipped", code)
            continue
        lon, lat = float(xy.loc[code, "lon"]), float(xy.loc[code, "lat"])
        if code in from_q:
            reach, how = from_q[code], "discharge_validated"
            dist_km = np.nan
        else:
            d, reach = tree.query([lon, lat])
            reach, how = int(reach), "nearest_centroid"
            dist_km = float(d) * 111.0
        rows.append(dict(
            station=code, lon=lon, lat=lat, reach=int(reach),
            upstream_km2=float(up_km2[int(reach)]), mapping=how,
            snap_km=dist_km, n_days=int((ssc.station == code).sum()),
            name=str(cat.set_index("code").nombre.get(code, "")),
        ))

    st = pd.DataFrame(rows)
    st["plausible"] = (
        (st.upstream_km2 >= MIN_REACH_AREA_KM2)
        & (st.snap_km.isna() | (st.snap_km <= MAX_SNAP_KM))
    )

    logger.info("mapping routes: %s", st.mapping.value_counts().to_dict())
    logger.info("%d of %d stations plausible (reach >= %.0f km2, snap <= %.0f km)",
                int(st.plausible.sum()), len(st), MIN_REACH_AREA_KM2, MAX_SNAP_KM)
    bad = st[~st.plausible]
    for _, r in bad.iterrows():
        logger.warning("  reject %s %-28s reach %5d  %8.0f km2  snap %.1f km",
                       r.station, r["name"][:28], r.reach, r.upstream_km2,
                       r.snap_km if np.isfinite(r.snap_km) else -1)

    wide = ssc.pivot_table(index="date", columns="station", values="ssc_mg_l", aggfunc="mean")
    wide = wide.reindex(pd.date_range(args.start, args.end, freq="D"))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out / "observed_ssc_daily.parquet")
    st.sort_values("n_days", ascending=False).to_csv(
        out / "observed_ssc_stations.csv", index=False)

    logger.info("wrote %s (%d days x %d stations)",
                out / "observed_ssc_daily.parquet", *wide.shape)

    # Coverage in the windows that matter, so Stage 2's window can be chosen on
    # evidence rather than by symmetry with Stage 1.
    print()
    print("usable stations per window (plausible mapping, >=30 days in window):")
    ok = set(st[st.plausible].station)
    for label, a, b in [("2011 La Nina", "2011-01-01", "2011-12-31"),
                        ("2013-2014 neutral", "2013-01-01", "2014-12-31"),
                        ("2015-2016 El Nino", "2015-01-01", "2016-12-31"),
                        ("2016-2017 El Nino", "2016-01-01", "2017-12-31")]:
        w = ssc[(ssc.date >= a) & (ssc.date <= b) & ssc.station.isin(ok)]
        g = w.groupby("station").size()
        g = g[g >= 30]
        print(f"   {label:20} {len(g):3d} stations, {len(w):6,} records")
    print()


if __name__ == "__main__":
    main()
