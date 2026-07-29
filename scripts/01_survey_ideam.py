#!/usr/bin/env python
"""Survey the IDEAM network and generate the formal data request.

This is the first script to run on the real data. It does three things:

1. ``--catalog``       download the station catalogue and resolve the placeholder
                       station codes in the config against reality
2. ``--download``      pull the openly published series (precipitation, level)
3. ``--write-request`` generate the Spanish-language request for the data that is
                       *not* published (SSC, discharge, rating curves)

Run (3) on day one. The sediment calibration is blocked until IDEAM replies, and
replies take weeks.

Usage
-----
    export SOCRATA_APP_TOKEN=...            # strongly recommended
    python scripts/01_survey_ideam.py --catalog
    python scripts/01_survey_ideam.py --write-request --requester "Name" --institution "Uni"
    python scripts/01_survey_ideam.py --download --variable precipitation --stations-from-catalog 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from mgbsed.config import load_config  # noqa: E402
from mgbsed.io import ideam  # noqa: E402
from mgbsed.utils import setup_logging  # noqa: E402


def do_catalog(client: ideam.IdeamClient, cfg, outdir: Path) -> pd.DataFrame:
    print("\n== Station catalogue: Magdalena-Cauca ==\n")
    cat = ideam.fetch_station_catalog(client, area_hidrografica="Magdalena Cauca")

    dest = outdir / "ideam_catalog_magdalena_cauca.csv"
    cat.to_csv(dest, index=False)
    print(f"  {len(cat):,} stations -> {dest.relative_to(REPO)}\n")

    print("  by category:")
    for cat_name, n in cat["categoria"].value_counts().items():
        print(f"    {n:>6}  {cat_name}")

    print("\n  by hydrographic zone (top 12):")
    for zone, n in cat["zona_hidrografica"].value_counts().head(12).items():
        print(f"    {n:>6}  {zone}")

    # Stations that measure sediment -- name these in the data request.
    sed = cat[cat["categoria"].astype(str).str.contains("edimento", case=False, na=False)]
    print(f"\n== Sediment-category stations: {len(sed)} ==\n")
    if len(sed):
        cols = ["code", "nombre", "corriente", "zona_hidrografica", "lon", "lat", "estado"]
        cols = [c for c in cols if c in sed.columns]
        print(sed[cols].to_string(index=False, max_colwidth=32))
        sed.to_csv(outdir / "ideam_sediment_stations.csv", index=False)
        print(f"\n  -> {(outdir / 'ideam_sediment_stations.csv').relative_to(REPO)}")
    else:
        print("  None found by category. Sediment measurements may be recorded under")
        print("  'Limnigráfica' stations without a distinct category -- ask IDEAM which")
        print("  stations in the Magdalena-Cauca have suspended-sediment records.")

    # Reconcile the config's placeholder codes with the catalogue.
    print("\n== Config station codes vs. catalogue ==\n")
    known = set(cat["code"])
    rows = []
    for st in cfg.stations:
        # Codes are zero-padded to 10 digits in the catalogue.
        padded = st.code.zfill(10)
        found = st.code in known or padded in known
        match = cat[cat["code"].isin({st.code, padded})]
        rows.append({
            "config_code": st.code,
            "config_name": st.name,
            "found": found,
            "catalog_name": match["nombre"].iloc[0] if len(match) else "",
            "catalog_lon": match["lon"].iloc[0] if len(match) else None,
            "catalog_lat": match["lat"].iloc[0] if len(match) else None,
            "config_lon": st.lon,
            "config_lat": st.lat,
        })
    check = pd.DataFrame(rows)
    print(check.to_string(index=False, max_colwidth=28))

    n_bad = int((~check["found"]).sum())
    if n_bad:
        print(f"\n  {n_bad} of {len(check)} config codes are NOT in the catalogue.")
        print("  They are placeholders. Pick real ones from the candidates below and")
        print("  update config/magdalena.yaml (removing the '# VERIFY' comments).")

        print("\n  Candidate hydrological stations on the Magdalena/Cauca main stems:")
        stream_col = "corriente" if "corriente" in cat.columns else None
        hydro = cat[cat["categoria"].astype(str).str.contains(
            "Limni|Sediment", case=False, na=False)]
        if stream_col:
            main = hydro[hydro[stream_col].astype(str).str.contains(
                "MAGDALENA|CAUCA", case=False, na=False)]
        else:
            main = hydro
        cols = [c for c in ["code", "nombre", stream_col, "zona_hidrografica",
                            "lon", "lat", "estado"] if c and c in main.columns]
        print(main[cols].head(40).to_string(index=False, max_colwidth=28))
        main.to_csv(outdir / "ideam_candidate_stations.csv", index=False)
        print(f"\n  full candidate list -> "
              f"{(outdir / 'ideam_candidate_stations.csv').relative_to(REPO)}")

    return cat


def do_download(client: ideam.IdeamClient, cfg, cat: pd.DataFrame | None,
                variable: str, n_stations: int, outdir: Path) -> None:
    print(f"\n== Downloading '{variable}' ==\n")

    if variable in ideam.UNPUBLISHED:
        print(f"  {variable} is NOT published openly.\n  {ideam.UNPUBLISHED[variable]}")
        return

    if cat is not None and n_stations > 0:
        wanted = "Pluvio|Climat" if variable == "precipitation" else "Limni"
        subset = cat[cat["categoria"].astype(str).str.contains(wanted, case=False, na=False)]
        codes = subset["code"].head(n_stations).tolist()
        print(f"  using the first {len(codes)} '{wanted}' stations from the catalogue")
    else:
        codes = [s.code.zfill(10) for s in cfg.stations]
        print(f"  using the {len(codes)} station codes from the config")

    if not codes:
        print("  no station codes to request")
        return

    # Include the warm-up period, not just the target years.
    long_df = ideam.fetch_series(
        client, variable, codes, cfg.period.warmup_start, cfg.period.end
    )
    if long_df.empty:
        print("  nothing returned. Check the station codes and the period.")
        return

    how = "sum" if variable == "precipitation" else "mean"
    # Require 12 of 24 hourly values before trusting a daily total -- summing a
    # partial day silently fabricates a dry day.
    min_hours = 12 if variable == "precipitation" else None
    wide = ideam.to_daily(long_df, how=how, min_hours=min_hours)
    wide = ideam.reindex_daily(wide, cfg.period.warmup_start, cfg.period.end)

    # Parquet is preferred but pyarrow is optional; never lose a download to it.
    try:
        dest = outdir / f"ideam_{variable}_daily.parquet"
        wide.to_parquet(dest)
    except Exception:
        dest = outdir / f"ideam_{variable}_daily.csv"
        wide.to_csv(dest)
        print("  (pyarrow not installed -- wrote CSV instead of parquet)")
    print(f"\n  {wide.shape[0]:,} days x {wide.shape[1]} stations -> "
          f"{dest.relative_to(REPO)}")

    print("\n== Completeness (top 15 by coverage) ==\n")
    report = ideam.completeness_report(wide)
    print(report.head(15).to_string(index=False, max_colwidth=22))
    report.to_csv(outdir / f"ideam_{variable}_completeness.csv", index=False)

    poor = report[report["completeness"] < 0.7]
    if len(poor):
        print(f"\n  {len(poor)} station(s) below 70% coverage -- unsuitable for daily")
        print("  calibration. Do not choose calibration stations from that group.")

    if cat is not None and variable == "precipitation" and wide.shape[1] >= 4:
        print("\n== Regional consistency of extremes ==\n")
        print("  The paper KEPT extremes corroborated by neighbouring stations rather")
        print("  than filtering them -- the peak-focused calibration depends on it.\n")
        flagged = ideam.regional_consistency_check(wide, cat)
        if flagged.empty:
            print("  no extremes flagged")
        else:
            print(flagged.head(20).to_string(index=False))
            flagged.to_csv(outdir / f"ideam_{variable}_extremes.csv", index=False)
            n_ok = int((flagged["corroborated"] == True).sum())  # noqa: E712
            print(f"\n  {len(flagged)} flagged, {n_ok} corroborated by neighbours (KEEP those)")


def do_request(client: ideam.IdeamClient, cfg, args, outdir: Path) -> None:
    print("\n== Generating the formal data request ==\n")

    codes: list[str] = []
    names: list[str] = []
    try:
        sed = ideam.sediment_stations(client)
        if len(sed):
            codes = sed["code"].tolist()
            names = sed["nombre"].astype(str).tolist()
            print(f"  naming {len(codes)} sediment-category stations from the catalogue")
    except Exception as exc:  # noqa: BLE001 -- the request must be writable offline
        print(f"  could not reach the catalogue ({exc}); falling back to config stations")

    if not codes:
        codes = [s.code for s in cfg.stations]
        names = [s.name for s in cfg.stations]
        print(f"  naming the {len(codes)} config stations (verify these codes!)")

    text = ideam.sediment_data_request_template(
        station_codes=codes,
        station_names=names,
        start=str(cfg.get("calibration.train_start", "1990-01-01"))[:10],
        end=str(cfg.period.end.date()),
        requester=args.requester,
        institution=args.institution,
    )
    dest = ideam.save_request(text, outdir / "ideam_data_request_es.txt")
    print(f"\n  -> {Path(dest).relative_to(REPO)}")
    print("\n  Submit at: https://atencionciudadano.ideam.gov.co/")
    print("  Do this now. Everything on the sediment side waits on the reply.\n")
    print("-" * 72)
    print(text)
    print("-" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/magdalena.yaml")
    ap.add_argument("--catalog", action="store_true", help="fetch and audit the catalogue")
    ap.add_argument("--download", action="store_true", help="download an open variable")
    ap.add_argument("--variable", default="precipitation",
                    choices=sorted(set(ideam.DATASETS) - {"catalog"}) + ["discharge", "ssc"])
    ap.add_argument("--stations-from-catalog", type=int, default=0,
                    metavar="N", help="download the first N catalogue stations")
    ap.add_argument("--write-request", action="store_true")
    ap.add_argument("--requester", default="")
    ap.add_argument("--institution", default="")
    ap.add_argument("--app-token", default=None)
    args = ap.parse_args()

    if not (args.catalog or args.download or args.write_request):
        ap.print_help()
        print("\nNothing selected. Start with:  --catalog --write-request\n")
        return 1

    setup_logging("INFO")
    cfg = load_config(args.config)

    outdir = REPO / "data" / "raw" / "ideam"
    outdir.mkdir(parents=True, exist_ok=True)
    client = ideam.IdeamClient(app_token=args.app_token, cache_dir=outdir / "cache")

    cat = None
    if args.catalog:
        cat = do_catalog(client, cfg, outdir)
    if args.download:
        if cat is None and args.stations_from_catalog > 0:
            cat = ideam.fetch_station_catalog(client, area_hidrografica="Magdalena Cauca")
        do_download(client, cfg, cat, args.variable, args.stations_from_catalog, outdir)
    if args.write_request:
        do_request(client, cfg, args, outdir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
