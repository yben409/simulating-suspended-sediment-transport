"""Discover which IDEAM rain gauges actually report 2016-2017, then download them.

Two passes, because a blind download is mostly wasted work: a 40-gauge probe found
only 15% of catalogue-"operating" gauges publish to the open-data feed, and the
ones that do publish at 10-minute resolution (~74k records per gauge over two
years, ~30M rows if you fetched all 2,689 candidates).

Pass 1 sends grouped-count queries in batches to learn the hit list.
Pass 2 downloads each surviving gauge and aggregates to daily *immediately*,
so peak memory stays at one chunk rather than the whole 30M-row table.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from mgbsed.io.ideam import DATASETS, IdeamClient, to_daily

logger = logging.getLogger("precip")

START = "2016-01-01T00:00:00"
END = "2018-01-01T00:00:00"


def discover(client: IdeamClient, codes: list[str], batch: int = 50) -> pd.DataFrame:
    """Return one row per gauge that has any record in the window."""
    found = []
    for i in range(0, len(codes), batch):
        chunk = codes[i : i + batch]
        quoted = "','".join(chunk)
        rows = client._get(
            DATASETS["precipitation"],
            {
                "$select": "codigoestacion, count(valorobservado) as n",
                "$where": (
                    f"codigoestacion in ('{quoted}') "
                    f"AND fechaobservacion >= '{START}' AND fechaobservacion < '{END}'"
                ),
                "$group": "codigoestacion",
                "$limit": 5000,
            },
        )
        if rows:
            found.extend(rows)
        logger.info(
            "discovery %d/%d gauges probed, %d with data so far",
            min(i + batch, len(codes)), len(codes), len(found),
        )
    if not found:
        return pd.DataFrame(columns=["code", "n"])
    df = pd.DataFrame(found).rename(columns={"codigoestacion": "code"})
    df["n"] = df["n"].astype(int)
    return df.sort_values("n", ascending=False).reset_index(drop=True)


def download_daily(client: IdeamClient, codes: list[str], batch: int = 8) -> pd.DataFrame:
    """Daily rainfall totals, wide (date x gauge). Aggregates per chunk."""
    dailies = []
    for i in range(0, len(codes), batch):
        chunk = codes[i : i + batch]
        raw = client.query(
            DATASETS["precipitation"],
            select="codigoestacion, fechaobservacion, valorobservado",
            where=(
                "codigoestacion in ('" + "','".join(chunk) + "') "
                f"AND fechaobservacion >= '{START}' AND fechaobservacion < '{END}'"
            ),
        )
        if raw.empty:
            continue
        dailies.append(to_daily(raw, how="sum"))
        logger.info(
            "downloaded %d/%d gauges (%d raw rows -> daily)",
            min(i + batch, len(codes)), len(codes), len(raw),
        )
    if not dailies:
        return pd.DataFrame()
    wide = pd.concat(dailies, axis=1)
    return wide.loc[:, ~wide.columns.duplicated()].sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="data/raw/ideam/precip_gauge_candidates.csv")
    ap.add_argument("--out-dir", default="data/raw/ideam")
    ap.add_argument("--min-records", type=int, default=2000,
                    help="drop gauges too sparse to interpolate from (~3 records/day)")
    ap.add_argument("--skip-discovery", action="store_true")
    ap.add_argument("--discover-batch", type=int, default=50,
                    help="gauges per grouped-count query; 200 exceeds the server timeout")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hit_path = out / "precip_gauges_with_data.csv"

    cand = pd.read_csv(args.candidates, dtype={"code": str})
    client = IdeamClient(timeout_s=300)

    if args.skip_discovery and hit_path.exists():
        hits = pd.read_csv(hit_path, dtype={"code": str})
        logger.info("reusing %d discovered gauges", len(hits))
    else:
        hits = discover(client, cand.code.tolist(), batch=args.discover_batch)
        hits = hits.merge(cand, on="code", how="left")
        hits.to_csv(hit_path, index=False)
        logger.info("discovery done: %d of %d gauges have data", len(hits), len(cand))

    usable = hits[hits.n >= args.min_records]
    logger.info(
        "%d gauges pass the >=%d record threshold (dropped %d as too sparse)",
        len(usable), args.min_records, len(hits) - len(usable),
    )

    wide = download_daily(client, usable.code.tolist())
    if wide.empty:
        logger.error("no precipitation downloaded")
        return

    dest = out / "precip_daily_2016_2017.csv"
    wide.to_csv(dest)
    cover = wide.notna().mean().sort_values()
    logger.info("wrote %s  (%d days x %d gauges)", dest, len(wide), wide.shape[1])
    logger.info("day-coverage per gauge: median %.2f, worst %.2f", cover.median(), cover.min())
    logger.info("basin-mean daily rainfall: %.2f mm/day", wide.mean(axis=1).mean())


if __name__ == "__main__":
    main()