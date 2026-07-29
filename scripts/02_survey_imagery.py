#!/usr/bin/env python
"""Count usable satellite scenes over the basin, before committing to the
remote-sensing validation.

Why this runs early
-------------------
The paper validated its simulated SSC against Sentinel-2 imagery for 2023-2024,
and even then cloud cover was its stated main constraint. For **2016-2017** the
situation is materially worse: Sentinel-2A flew alone until S2B became operational
in July 2017, giving a 10-day revisit, and the Magdalena basin is heavily clouded
year-round -- worst during exactly the rainy-season peaks the study is about.

So the honest question is not "how do we process the imagery" but "is there any
imagery to process". This script answers it in a few minutes, so the validation
can be rescoped now rather than in month three.

Landsat-8 OLI is included as the primary sensor: it has flown since 2013 with a
16-day revisit, so for this period it contributes more usable scenes than
Sentinel-2 does.

Usage
-----
    python scripts/02_survey_imagery.py
    python scripts/02_survey_imagery.py --max-cloud 60 --per-station
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from mgbsed.config import load_config  # noqa: E402
from mgbsed.utils import setup_logging  # noqa: E402


def station_bbox(lon: float, lat: float, buffer_deg: float = 0.05):
    """A small box around a gauge -- roughly +/-5 km at these latitudes."""
    return (lon - buffer_deg, lat - buffer_deg, lon + buffer_deg, lat + buffer_deg)


def summarise(df: pd.DataFrame, label: str, n_years: int) -> None:
    if df.empty:
        print(f"  {label}: NO usable scenes")
        return

    print(f"  {label}: {len(df)} scenes")
    by = df.groupby([df["datetime"].dt.year, "collection"]).size()
    for (year, coll), n in by.items():
        print(f"      {year}  {coll:<20} {n:>4}")

    # Median gap between consecutive scenes -- the effective revisit, which is
    # what determines whether a flood peak can be captured at all.
    if len(df) > 1:
        gaps = df["datetime"].sort_values().diff().dt.days.dropna()
        print(f"      median gap between scenes: {gaps.median():.0f} days "
              f"(worst {gaps.max():.0f})")
    print(f"      mean cloud cover: {df['cloud_pct'].mean():.0f}%")
    print(f"      average per year: {len(df) / max(n_years, 1):.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--max-cloud", type=float, default=None,
                    help="override remote_sensing.max_cloud_pct")
    ap.add_argument("--per-station", action="store_true",
                    help="also count scenes in a small box around each gauge")
    ap.add_argument("--buffer-deg", type=float, default=0.05)
    args = ap.parse_args()

    setup_logging("WARNING")
    cfg = load_config(args.config)

    from mgbsed.remote_sensing.ssc import search_imagery

    # The STAC dependencies are imported lazily *inside* search_imagery, so the
    # ImportError surfaces on the first call, not on this module import. Probe
    # them directly to give an actionable message instead of a traceback.
    missing = []
    for mod in ("pystac_client", "planetary_computer"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod.replace("_", "-"))
    if missing:
        print(f"\nCannot search imagery -- missing: {', '.join(missing)}")
        print("Install the remote-sensing extras:")
        print("  pip install pystac-client planetary-computer")
        print("\n(Everything else in the pipeline runs without them; only this")
        print(" feasibility survey and the imagery download need STAC access.)\n")
        return 1

    max_cloud = args.max_cloud or float(cfg.get("remote_sensing.max_cloud_pct", 40.0))
    collections = tuple(
        (cfg.get("remote_sensing.collections", {}) or {}).values()
    ) or ("landsat-c2-l2", "sentinel-2-l2a")

    start = str(cfg.period.start.date())
    end = str(cfg.period.end.date())
    n_years = max(cfg.period.end.year - cfg.period.start.year + 1, 1)

    area = cfg.get("data.climate.area")          # CDS order: N, W, S, E
    if area and len(area) == 4:
        north, west, south, east = area
        bbox = (west, south, east, north)
    else:
        bbox = (-78.0, 1.0, -71.0, 12.0)

    print("=" * 72)
    print("Satellite imagery availability survey")
    print("=" * 72)
    print(f"\nperiod:      {start} .. {end}  ({n_years} years)")
    print(f"bbox:        {bbox}")
    print(f"collections: {', '.join(collections)}")
    print(f"cloud limit: < {max_cloud:.0f}%\n")

    print("--- whole basin ---")
    basin = search_imagery(bbox, start, end, collections, max_cloud)
    summarise(basin, "basin-wide", n_years)

    outdir = REPO / "outputs" / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    if not basin.empty:
        basin.to_csv(outdir / "imagery_survey_basin.csv", index=False)
        print(f"\n  -> {(outdir / 'imagery_survey_basin.csv').relative_to(REPO)}")

    if args.per_station:
        print("\n--- per station (this is the number that matters) ---")
        print("  A basin-wide scene count is misleading: what the validation needs is")
        print("  cloud-free pixels over a specific gauge on a specific day.\n")
        rows = []
        for st in cfg.ssc_stations() or cfg.stations:
            sub = search_imagery(
                station_bbox(st.lon, st.lat, args.buffer_deg),
                start, end, collections, max_cloud,
            )
            n = len(sub)
            rows.append({
                "station": st.name,
                "code": st.code,
                "n_scenes": n,
                "per_year": n / max(n_years, 1),
                "mean_cloud_pct": float(sub["cloud_pct"].mean()) if n else float("nan"),
            })
            print(f"  {st.name:<20} {n:>4} scenes  ({n / max(n_years, 1):.1f}/yr)")

        table = pd.DataFrame(rows)
        table.to_csv(outdir / "imagery_survey_stations.csv", index=False)
        print(f"\n  -> {(outdir / 'imagery_survey_stations.csv').relative_to(REPO)}")

        thin = table[table["n_scenes"] < 10]
        if len(thin):
            print(f"\n  {len(thin)} station(s) have fewer than 10 scenes over the whole")
            print("  period. Those cannot support a meaningful validation -- say so")
            print("  explicitly rather than reporting statistics over a handful of points.")

    print("\n--- how to read this ---")
    print("  The paper matched satellite retrievals to in-situ SSC within +/-3 days and")
    print("  ended up with 51 validation samples for the entire Guaiba basin. Your")
    print("  ceiling here is (scenes) x (probability an in-situ sample falls within 3")
    print("  days) -- and the in-situ SSC does not exist yet either. If the counts above")
    print("  are thin, the defensible framing is a qualitative spatial-pattern")
    print("  comparison, not a quantitative validation.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
