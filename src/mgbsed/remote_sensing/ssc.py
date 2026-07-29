"""Remote-sensing SSC retrieval, following section 3.2 of the paper.

Method
------
1. Take the GLORIA dataset (Lehmann et al. 2023): ~4,000 paired in-situ
   hyperspectral remote-sensing reflectance (Rrs) and SSC measurements.
2. Keep freshwater samples only, to avoid fitting clear-water coastal spectra.
3. Convolve the hyperspectral Rrs to satellite bands with each sensor's spectral
   response function.
4. Train a Random Forest on Rrs plus band ratios (red/green, red-edge/red, NDCI).
5. Apply it to atmospherically corrected imagery and compare against the
   simulated SSC.

The paper obtained R = 0.83 / epsilon = 45% in-situ, and R = 0.91 / epsilon = 78%
against independent agency data -- worse accuracy but higher correlation, which is
what a bias-dominated error looks like.

A hard constraint specific to 2016-2017
---------------------------------------
The paper used Sentinel-2 for 2023-2024. For **2016-2017** that is a much weaker
instrument: S2A launched mid-2015 and flew alone until S2B became operational in
July 2017, so the revisit is 10 days for most of the target period. Combined with
Colombian cloud cover -- the paper already flags cloud as its main constraint --
usable scenes over the Magdalena will be sparse, and sparsest during exactly the
rainy-season peaks the study is about.

**Landsat-8 OLI is therefore the primary sensor here**, with Sentinel-2 as a
supplement from mid-2017. Expect single-digit usable scenes per station per year
and size the validation claims accordingly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("mgbsed.rs")

# Band centres [nm] and the names used in the reflectance frames.
SENSOR_BANDS = {
    "sentinel2_msi": {
        "B2": 492.4, "B3": 559.8, "B4": 664.6, "B5": 704.1,
        "B6": 740.5, "B7": 782.8, "B8": 832.8, "B8A": 864.7,
    },
    "landsat8_oli": {
        "B1": 442.9, "B2": 482.6, "B3": 561.3, "B4": 654.6, "B5": 864.6,
    },
}

# Approximate FWHM [nm] per band, for the Gaussian response used when the real
# spectral response function is unavailable.
SENSOR_FWHM = {
    "sentinel2_msi": {"B2": 66, "B3": 36, "B4": 31, "B5": 15,
                      "B6": 15, "B7": 20, "B8": 106, "B8A": 21},
    "landsat8_oli": {"B1": 16, "B2": 60, "B3": 57, "B4": 37, "B5": 28},
}

GLORIA_DOI = "https://doi.org/10.1594/PANGAEA.948492"


# ---------------------------------------------------------------------------
# spectral convolution
# ---------------------------------------------------------------------------


def gaussian_response(
    wavelengths: np.ndarray, centre: float, fwhm: float
) -> np.ndarray:
    """Normalised Gaussian spectral response.

    A stand-in for the real sensor response function. Adequate for narrow bands;
    for the wide NIR bands (S2 B8, 106 nm FWHM) it is a visible approximation, so
    prefer the official response tables when accuracy matters -- ESA publishes
    them for MSI and USGS for OLI.
    """
    w = np.asarray(wavelengths, dtype=float)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    r = np.exp(-0.5 * ((w - centre) / sigma) ** 2)
    total = r.sum()
    if total <= 0:
        raise ValueError(f"band at {centre} nm falls outside the supplied wavelengths")
    return r / total


def convolve_to_bands(
    hyperspectral: pd.DataFrame,
    sensor: str = "landsat8_oli",
    wavelengths: np.ndarray | None = None,
) -> pd.DataFrame:
    """Convolve hyperspectral Rrs to satellite bands.

    ``hyperspectral`` has one column per wavelength (column names parseable as
    numbers, as GLORIA ships them) and one row per sample.
    """
    if sensor not in SENSOR_BANDS:
        raise ValueError(f"unknown sensor {sensor!r}; expected {sorted(SENSOR_BANDS)}")

    if wavelengths is None:
        wavelengths = np.array(
            [float(str(c).replace("Rrs_", "").replace("Rrs", "")) for c in hyperspectral.columns],
            dtype=float,
        )
    values = hyperspectral.to_numpy(dtype=float)

    out = {}
    for band, centre in SENSOR_BANDS[sensor].items():
        fwhm = SENSOR_FWHM[sensor][band]
        in_range = (wavelengths >= centre - 3 * fwhm) & (wavelengths <= centre + 3 * fwhm)
        if in_range.sum() < 3:
            logger.warning("band %s (%.0f nm) has too few wavelengths; skipped", band, centre)
            continue
        w = gaussian_response(wavelengths[in_range], centre, fwhm)
        out[band] = values[:, in_range] @ w

    if not out:
        raise ValueError(
            f"no bands could be convolved for {sensor}; check that the column names "
            "are wavelengths in nm"
        )
    return pd.DataFrame(out, index=hyperspectral.index)


# ---------------------------------------------------------------------------
# band ratios
# ---------------------------------------------------------------------------


def band_ratios(bands: pd.DataFrame, sensor: str = "landsat8_oli") -> pd.DataFrame:
    """Compute the band ratios the paper's algorithm used.

    * ``red/green``  -- the classic turbidity index; rises monotonically with SSC
    * ``rededge/red`` -- extends the dynamic range at high SSC where red saturates
    * ``NDCI``        -- (Mishra & Mishra 2012) normalised difference of red-edge
                         and red; designed for chlorophyll but a useful shape
                         descriptor here
    * ``nir/red``    -- most sensitive at the highest concentrations

    **Landsat-8 OLI has no red-edge band.** For OLI the red-edge ratios are built
    from NIR (B5) instead, which is a genuine sensor difference, not a bug -- do
    not compare OLI and MSI ratio values directly, and train a separate model per
    sensor (:func:`train_ssc_model` does).
    """
    df = bands.copy()
    eps = 1e-8

    if sensor == "sentinel2_msi":
        green, red, rededge, nir = "B3", "B4", "B5", "B8A"
    elif sensor == "landsat8_oli":
        green, red, rededge, nir = "B3", "B4", "B5", "B5"
    else:
        raise ValueError(f"unknown sensor {sensor!r}")

    have = set(df.columns)
    if {green, red} <= have:
        df["red_green"] = df[red] / (df[green] + eps)
    if {rededge, red} <= have:
        df["rededge_red"] = df[rededge] / (df[red] + eps)
        df["ndci"] = (df[rededge] - df[red]) / (df[rededge] + df[red] + eps)
    if {nir, red} <= have:
        df["nir_red"] = df[nir] / (df[red] + eps)
    if {green, red, nir} <= have:
        # Total visible-NIR brightness: separates a turbid river from a dark,
        # clear one at similar ratio values.
        df["brightness"] = df[[green, red, nir]].sum(axis=1)

    return df


# ---------------------------------------------------------------------------
# GLORIA
# ---------------------------------------------------------------------------


# GLORIA_variables_and_methods.xlsx -> "Data headers" sheet: Water_body_type is a
# numeric code, NOT free text.
WATER_BODY_TYPE = {1: "Lake", 2: "Estuary", 3: "Coastal ocean", 4: "River", 5: "Other"}
# "Freshwater" for our purposes = inland water. Estuaries and coastal ocean are
# excluded because their optical regime (clearer, saltier, different particle
# composition) is not what a muddy Andean river looks like.
#
# Note this necessarily includes lakes: GLORIA has only 225 river samples with
# TSS, against ~3,000 lake samples. Restricting to rivers alone would leave far
# too few to train on, so lakes carry the model. They are reasonable optical
# analogues -- both are inland, sediment-and-CDOM waters -- but it does mean the
# training set is not dominated by flowing rivers. State this as a limitation.
FRESHWATER_TYPES = (1, 4, 5)


def load_gloria(
    directory: str | Path,
    freshwater_only: bool = True,
    ssc_min: float = 0.1,
    ssc_max: float = 2000.0,
    drop_flagged: bool = True,
    wavelength_range: tuple[float, float] = (400.0, 900.0),
    negative_tolerance: float = 0.10,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load GLORIA into ``(rrs, ssc, metadata)``.

    Point ``directory`` at the extracted ``GLORIA_2022`` folder. The dataset ships
    as several tables joined on ``GLORIA_ID``; this reads the two that matter:

        GLORIA_meta_and_lab.csv   TSS [g m-3], Water_body_type, lat/lon, date
        GLORIA_Rrs.csv            Rrs_350 .. Rrs_900, one column per nanometre
        GLORIA_qc_flags.csv       Suspect / Flagged quality flags (optional)

    Units: TSS is reported in ``g m-3``, which is numerically identical to mg/L,
    so no conversion is applied.

    Filtering, following the paper:
      * inland water only (see :data:`FRESHWATER_TYPES`),
      * TSS inside ``[ssc_min, ssc_max]`` -- near-zero is optically ill-posed and
        very high values are usually transcription errors,
      * rows flagged ``Suspect``/``Flagged`` by the GLORIA curators dropped,
      * wavelengths below 400 nm dropped by default: the UV end is the noisiest
        part of a field spectrum and no satellite band uses it.

    Returns the reflectance table, the target, and the surviving metadata (kept so
    the geographic coverage of the training set can be reported honestly).
    """
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    # Tolerate being pointed at the parent of the extracted folder.
    if not (directory / "GLORIA_meta_and_lab.csv").exists():
        nested = directory / "GLORIA_2022"
        if (nested / "GLORIA_meta_and_lab.csv").exists():
            directory = nested

    meta_path = directory / "GLORIA_meta_and_lab.csv"
    rrs_path = directory / "GLORIA_Rrs.csv"
    if not meta_path.exists() or not rrs_path.exists():
        raise FileNotFoundError(
            f"GLORIA tables not found in {directory}. Download GLORIA-2022.zip from "
            f"{GLORIA_DOI}, unzip it, and point remote_sensing.gloria.path at the "
            "extracted GLORIA_2022 folder."
        )

    meta = pd.read_csv(meta_path, low_memory=False)
    rrs = pd.read_csv(rrs_path, low_memory=False)
    logger.info("GLORIA: %d metadata rows, %d Rrs rows", len(meta), len(rrs))

    for frame, name in ((meta, "meta_and_lab"), (rrs, "Rrs")):
        if "GLORIA_ID" not in frame.columns:
            raise KeyError(f"GLORIA_ID missing from {name} -- cannot join the tables")

    n_start = len(meta)
    keep = pd.Series(True, index=meta.index)

    # --- inland water only ---------------------------------------------
    if freshwater_only:
        types = pd.to_numeric(meta["Water_body_type"], errors="coerce")
        keep &= types.isin(FRESHWATER_TYPES)
        logger.info(
            "inland-water filter (%s): %d -> %d rows",
            "/".join(WATER_BODY_TYPE[t] for t in FRESHWATER_TYPES),
            n_start, int(keep.sum()),
        )

    # --- quality flags --------------------------------------------------
    qc_path = directory / "GLORIA_qc_flags.csv"
    if drop_flagged and qc_path.exists():
        qc = pd.read_csv(qc_path, low_memory=False).set_index("GLORIA_ID")
        flag_cols = [c for c in ("Suspect", "Flagged") if c in qc.columns]
        if flag_cols:
            bad_ids = set(
                qc.index[qc[flag_cols].fillna(0).astype(float).sum(axis=1) > 0]
            )
            before = int(keep.sum())
            keep &= ~meta["GLORIA_ID"].isin(bad_ids)
            logger.info("quality flags: %d -> %d rows", before, int(keep.sum()))

    # --- target ---------------------------------------------------------
    ssc = pd.to_numeric(meta["TSS"], errors="coerce")       # g m-3 == mg/L
    before = int(keep.sum())
    keep &= ssc.between(ssc_min, ssc_max)
    logger.info(
        "TSS present and within [%.1f, %.0f] mg/L: %d -> %d rows",
        ssc_min, ssc_max, before, int(keep.sum()),
    )

    meta = meta.loc[keep].copy()
    ssc = ssc.loc[keep]

    # --- reflectance ----------------------------------------------------
    rrs_cols = [c for c in rrs.columns if str(c).startswith("Rrs_")]
    if not rrs_cols:
        raise KeyError("no 'Rrs_*' columns found in GLORIA_Rrs.csv")

    lo, hi = wavelength_range
    def _nm(col: str) -> float:
        return float(str(col).split("_")[1])

    rrs_cols = [c for c in rrs_cols if lo <= _nm(c) <= hi]
    logger.info("using %d wavelengths (%.0f-%.0f nm)", len(rrs_cols), lo, hi)

    rrs = rrs.set_index("GLORIA_ID")
    spectra = rrs.loc[
        rrs.index.intersection(meta["GLORIA_ID"]), rrs_cols
    ].apply(pd.to_numeric, errors="coerce")

    # Align the target and metadata to the spectra that actually exist.
    meta = meta.set_index("GLORIA_ID").loc[spectra.index]
    ssc.index = pd.Index(meta.index, name="GLORIA_ID") if len(ssc) == len(meta) else ssc.index
    ssc = pd.Series(pd.to_numeric(meta["TSS"], errors="coerce").to_numpy(),
                    index=spectra.index, name="ssc_mg_l")

    # --- gaps ------------------------------------------------------------
    # The upper wavelength limit is the single most important choice here. Many
    # field spectrometers stop near 800 nm, so requiring data at 865 nm (the NIR
    # band of both OLI and MSI) discards about two thirds of the samples:
    #
    #     400-900 nm (incl. NIR)      ~790 samples
    #     400-780 nm (visible+red-edge) ~2,300 samples
    #
    # NIR is the most sensitive band at high SSC, so this is a genuine trade-off
    # between sensitivity and sample size, not a defect. Train both and compare
    # (scripts/03_train_rs_model.py does).
    complete = spectra.notna().all(axis=1)
    n_gap = int((~complete).sum())
    if n_gap:
        logger.info(
            "%d of %d rows have gaps within %.0f-%.0f nm and are dropped. Lower the "
            "upper limit (e.g. 780 nm) to keep instruments that do not reach the NIR.",
            n_gap, len(spectra), lo, hi,
        )
    spectra = spectra.loc[complete]
    ssc = ssc.loc[complete]
    meta = meta.loc[complete]

    # --- negatives -------------------------------------------------------
    # Small negative Rrs in the tails is a routine sky-glint/baseline artefact,
    # not information. Clipping those to zero is standard practice and far better
    # than discarding the sample. Only spectra whose negative excursion is large
    # relative to their own peak are genuinely broken.
    peak = spectra.max(axis=1).replace(0, np.nan)
    most_negative = spectra.min(axis=1).clip(upper=0.0).abs()
    relative = (most_negative / peak).fillna(np.inf)

    broken = relative > negative_tolerance
    n_clipped = int(((most_negative > 0) & ~broken).sum())
    if int(broken.sum()):
        logger.info(
            "%d spectra have negative excursions exceeding %.0f%% of their peak and "
            "are dropped as unreliable", int(broken.sum()), 100 * negative_tolerance,
        )
    if n_clipped:
        logger.info("%d spectra had small negatives clipped to zero", n_clipped)

    spectra = spectra.loc[~broken].clip(lower=0.0)
    ssc = ssc.loc[~broken]
    meta = meta.loc[~broken]

    if spectra.empty:
        raise ValueError(
            "no usable GLORIA samples survived filtering -- relax ssc_min/ssc_max "
            "or set drop_flagged=False"
        )

    logger.info(
        "FINAL: %d samples, SSC %.2f-%.1f mg/L (median %.1f), %d water bodies, "
        "%d countries",
        len(ssc), ssc.min(), ssc.max(), ssc.median(),
        meta["Site_name"].nunique() if "Site_name" in meta else -1,
        meta["Country"].nunique() if "Country" in meta else -1,
    )
    return spectra.reset_index(drop=True), ssc.reset_index(drop=True), meta.reset_index()


# ---------------------------------------------------------------------------
# the retrieval model
# ---------------------------------------------------------------------------


@dataclass
class SSCRetrievalModel:
    """Random Forest SSC retrieval for one sensor."""

    sensor: str
    model: object = None
    features: list[str] = field(default_factory=list)
    log_target: bool = True
    train_metrics: dict[str, float] = field(default_factory=dict)
    test_metrics: dict[str, float] = field(default_factory=dict)
    ssc_range: tuple[float, float] = (np.nan, np.nan)

    def predict(self, reflectance: pd.DataFrame) -> np.ndarray:
        """Predict SSC [mg/L] from a band-reflectance frame.

        Values outside the training concentration range are clipped, not
        extrapolated: a Random Forest cannot extrapolate anyway, and clipping makes
        the ceiling explicit instead of letting it look like a physical result.
        """
        if self.model is None:
            raise RuntimeError("model has not been trained")
        feats = band_ratios(reflectance, self.sensor)
        missing = [f for f in self.features if f not in feats.columns]
        if missing:
            raise KeyError(f"reflectance frame is missing features: {missing}")

        X = feats[self.features].to_numpy(dtype=float)
        finite = np.isfinite(X).all(axis=1)
        out = np.full(len(X), np.nan)
        if finite.any():
            pred = self.model.predict(X[finite])
            if self.log_target:
                pred = np.expm1(pred)
            out[finite] = np.clip(pred, *self.ssc_range)
        return out


def train_ssc_model(
    rrs_hyperspectral: pd.DataFrame,
    ssc: pd.Series,
    sensor: str = "landsat8_oli",
    test_size: float = 0.30,
    n_estimators: int = 500,
    min_samples_leaf: int = 2,
    seed: int = 42,
) -> SSCRetrievalModel:
    """Train the retrieval on GLORIA, mirroring the paper's 70/30 split.

    Note this *is* a legitimate random split, unlike the time-series case: GLORIA
    samples come from many independent water bodies worldwide, so there is no
    temporal autocorrelation to leak. The paper split 70/30 the same way.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split

    from ..calibration import metrics as M

    bands = convolve_to_bands(rrs_hyperspectral, sensor)
    feats = band_ratios(bands, sensor)
    feature_names = list(feats.columns)

    X = feats.to_numpy(dtype=float)
    y = np.asarray(ssc, dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y) & (y > 0)
    X, y = X[ok], y[ok]

    if len(y) < 100:
        raise ValueError(f"only {len(y)} usable GLORIA samples -- too few to train")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed)

    est = RandomForestRegressor(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
        n_jobs=-1, random_state=seed,
    )
    est.fit(Xtr, np.log1p(ytr))

    def score(Xs, ys) -> dict[str, float]:
        p = np.maximum(np.expm1(est.predict(Xs)), 0.0)
        m = M.evaluate(pd.Series(ys), pd.Series(p),
                       metrics=["r", "eps_pct", "beta_pct", "mape_pct", "rmse"])
        # Correlation on the raw scale is dominated by the handful of highest
        # concentrations: on this data, removing 5 of 219 test points moves it
        # from 0.54 to 0.86. The paper's scatter plots are log-log and it reports
        # R beside the log-based epsilon, so r_log is the comparable figure.
        # Both are reported so the difference is visible rather than hidden.
        m["r_log"] = M.pearson_r(np.log10(np.maximum(ys, 1e-3)),
                                 np.log10(np.maximum(p, 1e-3)))
        return m

    train_m, test_m = score(Xtr, ytr), score(Xte, yte)
    logger.info(
        "%s retrieval: test R_log=%.3f (R_linear=%.3f) eps=%.1f%% bias=%.1f%% "
        "(n_train=%d, n_test=%d)",
        sensor, test_m["r_log"], test_m["r"], test_m["eps_pct"], test_m["beta_pct"],
        len(ytr), len(yte),
    )
    logger.info("paper's reference for comparison: R=0.83, eps=45%%, bias=26%% (in-situ)")

    return SSCRetrievalModel(
        sensor=sensor, model=est, features=feature_names, log_target=True,
        train_metrics=train_m, test_metrics=test_m,
        ssc_range=(float(y.min()), float(y.max())),
    )


# ---------------------------------------------------------------------------
# imagery search
# ---------------------------------------------------------------------------


def search_imagery(
    bbox: tuple[float, float, float, float],
    start: str,
    end: str,
    collections: tuple[str, ...] = ("landsat-c2-l2", "sentinel-2-l2a"),
    max_cloud_pct: float = 40.0,
    stac_endpoint: str = "https://planetarycomputer.microsoft.com/api/stac/v1",
) -> pd.DataFrame:
    """List candidate scenes over the basin, with cloud cover.

    Run this **before** committing to the remote-sensing validation. It answers
    the question that decides whether that part of the study is feasible at all:
    how many usable scenes exist over the Magdalena in 2016-2017? If the answer is
    a handful, say so up front rather than presenting a validation built on five
    pixels.
    """
    try:
        import planetary_computer
        import pystac_client
    except ImportError as exc:  # pragma: no cover
        raise ImportError("search_imagery needs pystac-client and planetary-computer") from exc

    catalog = pystac_client.Client.open(
        stac_endpoint, modifier=planetary_computer.sign_inplace
    )
    search = catalog.search(
        collections=list(collections),
        bbox=list(bbox),
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud_pct}},
    )

    rows = []
    for item in search.items():
        rows.append({
            "id": item.id,
            "collection": item.collection_id,
            "datetime": pd.Timestamp(item.datetime).tz_localize(None),
            "cloud_pct": item.properties.get("eo:cloud_cover", np.nan),
            "platform": item.properties.get("platform", ""),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        logger.warning(
            "no scenes found for %s in %s..%s under %.0f%% cloud",
            collections, start, end, max_cloud_pct,
        )
        return df

    df = df.sort_values("datetime").reset_index(drop=True)
    per_year = df.groupby([df["datetime"].dt.year, "collection"]).size()
    logger.info("usable scenes by year and collection:\n%s", per_year.to_string())
    return df


def match_to_insitu(
    satellite: pd.DataFrame,
    insitu: pd.Series,
    window_days: int = 3,
    time_column: str = "datetime",
    value_column: str = "ssc_mg_l",
) -> pd.DataFrame:
    """Pair satellite retrievals with in-situ SSC within +/- ``window_days``.

    The paper used the same +/-3 day window and ended up with 51 validation
    samples for the whole Guaiba basin. Two consequences to carry forward:
    a 3-day offset is itself an error source in a river whose SSC changes within
    hours, and the resulting sample sizes are small enough that a single outlier
    moves the reported statistics.
    """
    if satellite.empty or insitu.empty:
        return pd.DataFrame(columns=["sat_time", "insitu_time", "lag_days",
                                     "sat_ssc", "insitu_ssc"])

    sat = satellite.dropna(subset=[time_column, value_column]).sort_values(time_column)
    obs = insitu.dropna().sort_index()

    rows = []
    tolerance = pd.Timedelta(days=window_days)
    obs_times = obs.index.to_numpy()

    for _, r in sat.iterrows():
        t = pd.Timestamp(r[time_column])
        deltas = np.abs(obs_times - np.datetime64(t))
        k = int(np.argmin(deltas))
        lag = pd.Timedelta(deltas[k])
        if lag <= tolerance:
            rows.append({
                "sat_time": t,
                "insitu_time": pd.Timestamp(obs_times[k]),
                "lag_days": lag.total_seconds() / 86400.0,
                "sat_ssc": float(r[value_column]),
                "insitu_ssc": float(obs.iloc[k]),
            })

    out = pd.DataFrame(rows)
    logger.info(
        "matched %d of %d satellite retrievals to in-situ SSC within +/-%d days",
        len(out), len(sat), window_days,
    )
    if len(out) < 20:
        logger.warning(
            "only %d matched pairs -- report the validation as indicative, and quote "
            "the sample size wherever the statistics appear", len(out),
        )
    return out


def optical_depth_note(ssc_mg_l: float) -> str:
    """Explain what a surface retrieval can and cannot see, for a given SSC.

    The paper makes this limitation explicit: remote sensing sees only the top of
    the water column, roughly ``1/Kd``. Maciel et al. (2020) report Kd ~2 m^-1 at
    7.7 mg/L in Amazonian lakes (~0.5 m optical depth), falling to ~0.2 m at
    50 mg/L. So at the concentrations a Magdalena flood carries, the satellite
    sees the top ~20 cm, while the model reports a depth-integrated concentration.

    Comparing them assumes a well-mixed column. In a deep, stratified river during
    a flood that assumption is weak, and it biases the comparison in a direction
    that depends on whether sediment is concentrated near the bed (usually yes).
    """
    ssc = max(float(ssc_mg_l), 0.1)
    # Rough scaling from the two reported anchor points.
    kd = 2.0 * (ssc / 7.7) ** 0.6
    depth = 1.0 / max(kd, 1e-3)
    return (
        f"At SSC = {ssc:.0f} mg/L, Kd ~ {kd:.1f} m^-1, so the satellite senses "
        f"roughly the top {depth:.2f} m. The model reports a depth-integrated "
        "concentration; the comparison assumes a well-mixed column."
    )
