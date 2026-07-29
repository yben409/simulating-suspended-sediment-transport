"""Exploratory data analysis of the IDEAM observations -- no model output.

Produces three figures in outputs/eda/:

  1_availability.png    station x year coverage, sediment and discharge
  2_enso_contrast.png   SSC and Q distributions, La Nina 2010-12 vs El Nino 2015-16
  3_rating_curves.png   SSC vs Q per station, log-log, coloured by ENSO phase

Figure 2 is the one that matters most right now: it tests the study's premise
using only measurements. If the two ENSO phases are indistinguishable in the raw
data, the research design is wrong and calibrating the model will not rescue it.

Usage
-----
    PYTHONPATH=src python scripts/11_plot_observations.py
"""
from __future__ import annotations

import argparse
import glob
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("eda")


def load_sediment(dhime_dir: str) -> pd.DataFrame:
    """Long-format daily SSC in mg/L: station, date, value."""
    from mgbsed.io.ideam import load_dhime_csv

    df = load_dhime_csv(dhime_dir)
    df = df[df.variable == "CM"].copy()
    out = pd.DataFrame({
        "station": df.station.astype(str).str.zfill(10),
        "date": pd.to_datetime(df.datetime).dt.floor("D"),
        "value": pd.to_numeric(df.value, errors="coerce"),
    }).dropna()
    # One value per station-day. DHIME occasionally repeats a day across exports
    # with overlapping periods; a duplicate would double-count in the coverage
    # heat map and distort the rating-curve fit.
    before = len(out)
    out = out.groupby(["station", "date"], as_index=False).value.mean()
    if before != len(out):
        logger.info("sediment: collapsed %d duplicate station-days", before - len(out))
    return out


def load_discharge(discharge_dir: str) -> pd.DataFrame:
    """Long-format daily mean discharge in m3/s: station, date, value."""
    files = sorted(glob.glob(str(Path(discharge_dir) / "*.csv")))
    if not files:
        raise FileNotFoundError(f"no discharge CSVs in {discharge_dir}")

    frames = []
    for f in files:
        d = pd.read_csv(f, dtype={"CodigoEstacion": str})
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    units = set(df.Unidad.dropna().unique())
    if units - {"m^3/s"}:
        raise ValueError(f"unexpected discharge units: {units}; expected only m^3/s")

    out = pd.DataFrame({
        "station": df.CodigoEstacion.astype(str).str.zfill(10),
        "date": pd.to_datetime(df.Fecha, errors="coerce").dt.floor("D"),
        "value": pd.to_numeric(df.Valor, errors="coerce"),
    }).dropna()
    before = len(out)
    out = out.groupby(["station", "date"], as_index=False).value.mean()
    if before != len(out):
        logger.info("discharge: collapsed %d duplicate station-days", before - len(out))
    return out


def station_names(catalog: str) -> dict[str, str]:
    cat = pd.read_csv(catalog, dtype=str)
    codes = cat.codigo.str.zfill(10)
    # Strip the "[21087050]" suffix DHIME appends to every station name.
    names = cat.nombre.str.replace(r"\s*\[\d+\]\s*$", "", regex=True).str.title()
    return dict(zip(codes, names, strict=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dhime", default="data/raw/ideam/dhime")
    ap.add_argument("--discharge", default="data/raw/ideam/discharge")
    ap.add_argument("--catalog", default="data/raw/ideam/ideam_catalog_magdalena_cauca.csv")
    ap.add_argument("--out-dir", default="outputs/eda")
    ap.add_argument("--first-year", type=int, default=2008)
    ap.add_argument("--last-year", type=int, default=2018)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    import matplotlib
    matplotlib.use("Agg")

    from mgbsed.viz import observations as obs

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sed = load_sediment(args.dhime)
    dis = load_discharge(args.discharge)
    names = station_names(args.catalog)
    logger.info("sediment : %7d station-days, %3d stations, %s .. %s",
                len(sed), sed.station.nunique(), sed.date.min().date(), sed.date.max().date())
    logger.info("discharge: %7d station-days, %3d stations, %s .. %s",
                len(dis), dis.station.nunique(), dis.date.min().date(), dis.date.max().date())

    paired = set(sed.station) & set(dis.station)
    logger.info("stations with BOTH variables: %d", len(paired))

    logger.info("figure 1: availability")
    ms, md = obs.plot_availability(sed, dis, out / "1_availability.png",
                                   years=(args.first_year, args.last_year))

    logger.info("figure 2: ENSO contrast")
    cs, cd = obs.plot_enso_contrast(sed, dis, out / "2_enso_contrast.png")

    logger.info("figure 3: rating curves")
    table = obs.plot_rating_curves(sed, dis, out / "3_rating_curves.png", names=names)
    if not table.empty:
        table.to_csv(out / "rating_curves.csv", index=False)
        logger.info("rating-curve exponents: median beta %.2f, median r %.2f",
                    table.beta.median(), table.r.median())

    # The numbers behind figure 2, so the contrast can be quoted rather than
    # eyeballed off a boxplot.
    rows = []
    for label, df in (("SSC (mg/L)", sed), ("Q (m3/s)", dis)):
        d = df.copy()
        for phase, (a, b) in obs.ENSO_EVENTS.items():
            sel = d[(d.date >= pd.Timestamp(a)) & (d.date <= pd.Timestamp(b))]
            rows.append(dict(variable=label, phase=phase, n=len(sel),
                             median=sel.value.median(), mean=sel.value.mean(),
                             p90=sel.value.quantile(0.90),
                             stations=sel.station.nunique()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "enso_summary.csv", index=False)
    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
