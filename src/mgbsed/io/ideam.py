"""IDEAM hydrometeorological data client (Colombia).

What is actually available -- verified against the live API, 2026-07
======================================================================
IDEAM publishes raw station data on the national open-data portal
(``www.datos.gov.co``, a Socrata instance). The datasets that exist are:

    hp9r-jxuu   Catalogo Nacional de Estaciones del IDEAM   (station metadata)
    s54a-sgyg   Precipitacion                               (mm)
    sbwg-7ju4   Temperatura Ambiente del Aire               (degC)
    ccvq-rp9s   Temperatura Maxima del Aire                 (degC)
    62tk-nxj5   Presion Atmosferica                         (mb)
    debm-5t2v   Humedad del Aire                            (%)
    sgfv-3yp8   Velocidad del Viento                        (m/s)
    bdmn-sqnh   Nivel Instantaneo del Rio                   (m)
    vfth-yucv   Nivel Maximo del Rio                        (m)
    pt9a-aamx   Nivel Minimo del Rio                        (m)

**Two things are NOT published openly, and both are on the critical path:**

1. **Discharge (caudal).** Only river *level* is open. Q must either come from
   IDEAM's rating curves (not published) or be requested formally. As a stopgap,
   :func:`fit_rating_curve` fits a power law from any level/discharge pairs you
   do obtain, and :func:`level_to_discharge` applies it.

2. **Suspended sediment concentration.** There is no open SSC dataset at all.
   This must be requested through the IDEAM citizen-service portal
   (https://atencionciudadano.ideam.gov.co/) -- which is exactly why the
   supervisor sent that link. Use :func:`sediment_data_request_template` to
   generate the request, and **submit it first**: without observed SSC there is
   nothing to calibrate the sediment module against, and the whole
   Fagundes et al. (2026) methodology reduces to an uncalibrated MUSLE run.

Practical constraints
---------------------
* These datasets cover all of Colombia at sub-daily resolution and run to
  hundreds of millions of rows. **Never issue an unfiltered or aggregate query**
  -- always filter by station code and date range. Aggregates over the full
  table time out.
* Register a free Socrata app token and pass it as ``app_token`` (or set
  ``SOCRATA_APP_TOKEN``). Without one you are throttled hard.
* Coordinate trap: in the station catalogue the nested ``ubicaci_n`` object has
  ``latitude`` and ``longitude`` **swapped**. Use the flat ``latitud`` /
  ``longitud`` columns, which :func:`fetch_station_catalog` does.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger("mgbsed.ideam")

SOCRATA_DOMAIN = "https://www.datos.gov.co"
CATALOG_API = "https://api.us.socrata.com/api/catalog/v1"

DATASETS = {
    "catalog": "hp9r-jxuu",
    "precipitation": "s54a-sgyg",
    "temperature": "sbwg-7ju4",
    "temperature_max": "ccvq-rp9s",
    "pressure": "62tk-nxj5",
    "humidity": "debm-5t2v",
    "wind_speed": "sgfv-3yp8",
    "level_instant": "bdmn-sqnh",
    "level_max": "vfth-yucv",
    "level_min": "pt9a-aamx",
}

# Variables IDEAM does not publish openly. Present so calling code can fail with
# an actionable message instead of a KeyError.
UNPUBLISHED = {
    "discharge": (
        "IDEAM does not publish discharge on datos.gov.co. Either request the "
        "rating curves / Q series via https://atencionciudadano.ideam.gov.co/ or "
        "derive Q from the open level series with fit_rating_curve()."
    ),
    "ssc": (
        "IDEAM does not publish suspended sediment concentration on datos.gov.co. "
        "Submit a formal request via https://atencionciudadano.ideam.gov.co/ -- see "
        "sediment_data_request_template(). This is the critical-path dataset for "
        "calibrating the sediment module."
    ),
}

# Column names differ between the catalogue and the observation datasets.
OBS_COLUMNS = {
    "station": "codigoestacion",
    "date": "fechaobservacion",
    "value": "valorobservado",
    "name": "nombreestacion",
    "sensor_desc": "descripcionsensor",
    "unit": "unidadmedida",
}


class IdeamError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# low-level client
# ---------------------------------------------------------------------------


@dataclass
class IdeamClient:
    """Thin, polite Socrata client with paging and retries.

    Parameters
    ----------
    app_token
        Socrata app token. Falls back to ``$SOCRATA_APP_TOKEN``. Strongly
        recommended -- anonymous requests share a small throttle pool.
    page_size
        Rows per request. 50,000 is the Socrata maximum.
    cache_dir
        If set, every completed query is cached as Parquet. Re-running the
        pipeline then costs nothing, which matters because a full basin download
        is hours of requests.
    """

    app_token: str | None = None
    page_size: int = 50_000
    timeout_s: int = 120
    max_retries: int = 4
    pause_s: float = 0.2
    cache_dir: Path | None = None

    def __post_init__(self) -> None:
        self.app_token = self.app_token or os.environ.get("SOCRATA_APP_TOKEN")
        if not self.app_token:
            logger.warning(
                "no Socrata app token set -- requests will be throttled. Register one "
                "free at https://evergreen.data.socrata.com/signup and export "
                "SOCRATA_APP_TOKEN"
            )
        self.session = requests.Session()
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- raw request ----------------------------------------------------

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "application/json"}
        if self.app_token:
            h["X-App-Token"] = self.app_token
        return h

    def _get(self, dataset_id: str, params: dict) -> list[dict]:
        url = f"{SOCRATA_DOMAIN}/resource/{dataset_id}.json"
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(
                    url, params=params, headers=self._headers(), timeout=self.timeout_s
                )
                if resp.status_code == 429:
                    wait = 2.0 * (attempt + 1)
                    logger.warning("throttled by Socrata; sleeping %.0f s", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                wait = 1.5 * (attempt + 1)
                logger.warning(
                    "request failed (attempt %d/%d): %s -- retrying in %.1f s",
                    attempt + 1, self.max_retries, exc, wait,
                )
                time.sleep(wait)

        raise IdeamError(
            f"query failed after {self.max_retries} attempts on {dataset_id}: {last_exc}"
        )

    def query(
        self,
        dataset_id: str,
        select: str | None = None,
        where: str | None = None,
        order: str | None = None,
        limit: int | None = None,
        cache_key: str | None = None,
    ) -> pd.DataFrame:
        """Run a paged SoQL query and return all rows.

        Always pass a ``where`` clause narrow enough that the result is bounded;
        these tables are far too large to scan.
        """
        cached = self._cache_read(cache_key)
        if cached is not None:
            return cached

        frames: list[pd.DataFrame] = []
        offset = 0
        # Paging needs a deterministic order, or rows can repeat/vanish between
        # pages. Default to the station+date key.
        order = order or f"{OBS_COLUMNS['station']},{OBS_COLUMNS['date']}"

        while True:
            page = min(self.page_size, (limit - offset) if limit else self.page_size)
            if page <= 0:
                break

            params = {"$limit": page, "$offset": offset, "$order": order}
            if select:
                params["$select"] = select
            if where:
                params["$where"] = where

            rows = self._get(dataset_id, params)
            if not rows:
                break

            frames.append(pd.DataFrame(rows))
            offset += len(rows)
            logger.info("  fetched %d rows (total %d)", len(rows), offset)

            if len(rows) < page:
                break
            time.sleep(self.pause_s)

        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        self._cache_write(cache_key, df)
        return df

    # -- caching ---------------------------------------------------------
    #
    # Caching is an optimisation and must never be able to fail a query. An
    # earlier version let a missing parquet engine raise, which silently
    # discarded thousands of successfully downloaded rows and sent the caller
    # down a fallback path. Parquet is preferred; CSV is the fallback; no cache
    # at all is still a correct outcome.

    def _cache_paths(self, cache_key: str | None) -> list:
        if not cache_key or self.cache_dir is None:
            return []
        return [self.cache_dir / f"{cache_key}.parquet",
                self.cache_dir / f"{cache_key}.csv"]

    def _cache_read(self, cache_key: str | None) -> pd.DataFrame | None:
        for path in self._cache_paths(cache_key):
            if not path.exists():
                continue
            try:
                df = (pd.read_parquet(path) if path.suffix == ".parquet"
                      else pd.read_csv(path, dtype=str))
                logger.info("cache hit: %s (%d rows)", path.name, len(df))
                return df
            except Exception as exc:  # noqa: BLE001
                logger.warning("ignoring unreadable cache %s: %s", path.name, exc)
        return None

    def _cache_write(self, cache_key: str | None, df: pd.DataFrame) -> None:
        if not cache_key or self.cache_dir is None or df.empty:
            return
        parquet_path, csv_path = self._cache_paths(cache_key)
        try:
            df.to_parquet(parquet_path, index=False)
            return
        except Exception as exc:  # noqa: BLE001
            logger.info(
                "parquet cache unavailable (%s); falling back to CSV. Install pyarrow "
                "for smaller, faster caches.", type(exc).__name__,
            )
        try:
            df.to_csv(csv_path, index=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not cache %s: %s -- continuing uncached", cache_key, exc)


# ---------------------------------------------------------------------------
# station catalogue
# ---------------------------------------------------------------------------


def fetch_station_catalog(
    client: IdeamClient,
    area_hidrografica: str | None = "Magdalena Cauca",
    categories: list[str] | None = None,
    only_active: bool = False,
) -> pd.DataFrame:
    """Download the national station catalogue, optionally filtered.

    Note the hydrographic area is spelled ``"Magdalena Cauca"`` (space, no
    hyphen) in this dataset. Category values include ``Pluviométrica``,
    ``Limnigráfica``, ``Limnimétrica``, ``Climática Principal``,
    ``Sedimentos`` -- the last one is how you find stations that *measure*
    sediment even though the measurements themselves are not published.

    Returns a frame with clean numeric ``lon``/``lat`` columns.
    """
    clauses = []
    if area_hidrografica:
        clauses.append(f"area_hidrografica='{area_hidrografica}'")
    if only_active:
        clauses.append("estado='Activa'")
    if categories:
        opts = ",".join(f"'{c}'" for c in categories)
        clauses.append(f"categoria in({opts})")

    where = " AND ".join(clauses) if clauses else None
    df = client.query(
        DATASETS["catalog"],
        where=where,
        order="codigo",
        cache_key=f"catalog_{area_hidrografica or 'all'}".replace(" ", "_"),
    )
    if df.empty:
        raise IdeamError(f"station catalogue query returned nothing (where={where!r})")

    # The nested `ubicaci_n` object has latitude/longitude swapped; the flat
    # columns are correct. Use the flat ones and never the nested object.
    df["lon"] = pd.to_numeric(df.get("longitud"), errors="coerce")
    df["lat"] = pd.to_numeric(df.get("latitud"), errors="coerce")
    df["altitude_m"] = pd.to_numeric(df.get("altitud"), errors="coerce")
    df["code"] = df["codigo"].astype(str).str.strip()

    bad = df["lon"].isna() | df["lat"].isna()
    if bad.any():
        logger.warning("dropping %d stations with unusable coordinates", int(bad.sum()))
        df = df.loc[~bad].copy()

    # Colombia's bounding box -- catches any residual lat/lon transposition.
    outside = ~(
        df["lon"].between(-82.0, -66.0) & df["lat"].between(-4.5, 13.5)
    )
    if outside.any():
        logger.warning(
            "%d stations fall outside Colombia's bounding box; check for swapped "
            "lat/lon in the source rows", int(outside.sum()),
        )
        df = df.loc[~outside].copy()

    logger.info("station catalogue: %d stations", len(df))
    return df.reset_index(drop=True)


def sediment_stations(client: IdeamClient) -> pd.DataFrame:
    """Stations in the Magdalena-Cauca whose category mentions sediment.

    These are the stations to name explicitly in the formal data request -- the
    Magdalena analogue of the paper's Rio Pardo / Mucum / Barca do Cai /
    Campo Bom.
    """
    cat = fetch_station_catalog(client, area_hidrografica="Magdalena Cauca")
    mask = cat["categoria"].astype(str).str.contains("edimento", case=False, na=False)
    out = cat.loc[mask].copy()
    logger.info("found %d sediment-category stations in the Magdalena-Cauca", len(out))
    return out


def stations_in_bbox(
    catalog: pd.DataFrame, lon_min: float, lat_min: float, lon_max: float, lat_max: float
) -> pd.DataFrame:
    return catalog[
        catalog["lon"].between(lon_min, lon_max) & catalog["lat"].between(lat_min, lat_max)
    ].copy()


# ---------------------------------------------------------------------------
# time series
# ---------------------------------------------------------------------------


def fetch_series(
    client: IdeamClient,
    variable: str,
    station_codes: list[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    chunk_stations: int = 25,
) -> pd.DataFrame:
    """Download raw observations for a variable and a set of stations.

    Returns a long frame with columns ``station, datetime, value``.

    Stations are requested in chunks so a single failure does not lose the whole
    download, and so the SoQL ``in(...)`` clause stays a reasonable length.
    """
    if variable in UNPUBLISHED:
        raise IdeamError(UNPUBLISHED[variable])
    if variable not in DATASETS:
        raise IdeamError(
            f"unknown variable {variable!r}; available: {sorted(DATASETS)} "
            f"(unpublished: {sorted(UNPUBLISHED)})"
        )

    dataset_id = DATASETS[variable]
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    codes = [str(c).strip() for c in station_codes]

    frames = []
    for i in range(0, len(codes), chunk_stations):
        chunk = codes[i : i + chunk_stations]
        # Station codes are zero-padded strings in these datasets; quote them.
        opts = ",".join(f"'{c}'" for c in chunk)
        where = (
            f"{OBS_COLUMNS['station']} in({opts}) AND "
            f"{OBS_COLUMNS['date']} >= '{start:%Y-%m-%dT00:00:00}' AND "
            f"{OBS_COLUMNS['date']} <= '{end:%Y-%m-%dT23:59:59}'"
        )
        logger.info(
            "fetching %s for %d stations (%d/%d) %s..%s",
            variable, len(chunk), i // chunk_stations + 1,
            (len(codes) - 1) // chunk_stations + 1, start.date(), end.date(),
        )
        df = client.query(
            dataset_id,
            select=f"{OBS_COLUMNS['station']},{OBS_COLUMNS['date']},{OBS_COLUMNS['value']}",
            where=where,
            cache_key=f"{variable}_{start:%Y%m%d}_{end:%Y%m%d}_{i:04d}",
        )
        if not df.empty:
            frames.append(df)

    if not frames:
        logger.warning("no %s data returned for the requested stations/period", variable)
        return pd.DataFrame(columns=["station", "datetime", "value"])

    raw = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "station": raw[OBS_COLUMNS["station"]].astype(str).str.strip(),
        "datetime": pd.to_datetime(raw[OBS_COLUMNS["date"]], errors="coerce"),
        "value": pd.to_numeric(raw[OBS_COLUMNS["value"]], errors="coerce"),
    })
    return out.dropna(subset=["datetime"]).sort_values(["station", "datetime"])


def to_daily(
    long_df: pd.DataFrame,
    how: str = "sum",
    min_hours: int | None = None,
) -> pd.DataFrame:
    """Aggregate sub-daily observations to a daily wide frame.

    ``how="sum"`` for precipitation, ``"mean"`` for level/temperature/wind.

    ``min_hours`` marks a day as missing (NaN) unless at least that many
    observations exist. Set it for precipitation: silently summing 3 of 24 hourly
    values produces a fake dry day, and the paper's whole calibration hinges on
    the rainfall extremes being real. The paper made exactly this aggregation
    step ("hourly data from telemetric stations aggregated into daily").
    """
    if long_df.empty:
        return pd.DataFrame()

    df = long_df.copy()
    df["date"] = df["datetime"].dt.floor("D")

    grouped = df.groupby(["date", "station"])["value"]
    agg = getattr(grouped, how)()
    counts = grouped.count()

    if min_hours is not None:
        agg = agg.where(counts >= min_hours)

    wide = agg.unstack("station").sort_index()
    wide.index.name = "date"
    return wide


def reindex_daily(wide: pd.DataFrame, start, end) -> pd.DataFrame:
    """Put a daily frame on a gapless calendar so missing days are explicit NaNs."""
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D", name="date")
    return wide.reindex(idx)


# ---------------------------------------------------------------------------
# level -> discharge
# ---------------------------------------------------------------------------


@dataclass
class RatingCurve:
    """Power-law stage-discharge relation ``Q = a * (h - h0)^b``."""

    a: float
    b: float
    h0: float = 0.0
    station: str = ""
    n_points: int = 0
    r2: float = np.nan
    h_min: float = np.nan
    h_max: float = np.nan

    def __call__(self, level_m) -> np.ndarray:
        h = np.asarray(level_m, dtype=float)
        return np.where(h > self.h0, self.a * np.power(np.maximum(h - self.h0, 0.0), self.b), 0.0)

    def extrapolation_flag(self, level_m) -> np.ndarray:
        """True where the stage is outside the fitted range.

        Flood peaks are precisely where a rating curve is least reliable and most
        extrapolated -- and precisely what this study is about. Always report the
        fraction of flagged days alongside any peak discharge.
        """
        h = np.asarray(level_m, dtype=float)
        return (h < self.h_min) | (h > self.h_max)


def fit_rating_curve(
    level_m,
    discharge_m3s,
    h0: float | None = None,
    station: str = "",
) -> RatingCurve:
    """Fit ``Q = a (h - h0)^b`` by least squares in log space.

    If ``h0`` is not given it is chosen by a coarse scan that maximises the
    log-log linearity -- the standard practical approach when the true datum is
    unknown.

    Needs paired level and discharge measurements, which you must obtain from
    IDEAM. It is a stopgap, not a substitute for their official curves: IDEAM's
    are segmented by flow range and revised after channel change, and a single
    power law will mis-estimate exactly the flood peaks this study targets.
    """
    h = np.asarray(level_m, dtype=float)
    q = np.asarray(discharge_m3s, dtype=float)
    mask = np.isfinite(h) & np.isfinite(q) & (q > 0)
    h, q = h[mask], q[mask]

    if h.size < 10:
        raise ValueError(f"need at least 10 paired points to fit a rating curve, got {h.size}")

    def _fit(h0_try: float) -> tuple[float, float, float]:
        x = h - h0_try
        ok = x > 1e-6
        if ok.sum() < 10:
            return np.nan, np.nan, -np.inf
        lx, ly = np.log(x[ok]), np.log(q[ok])
        b, log_a = np.polyfit(lx, ly, 1)
        pred = log_a + b * lx
        ss_res = float(np.sum((ly - pred) ** 2))
        ss_tot = float(np.sum((ly - ly.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else -np.inf
        return float(np.exp(log_a)), float(b), r2

    if h0 is None:
        candidates = np.linspace(h.min() - 3.0 * h.std() - 0.1, h.min() - 1e-3, 60)
        best = max((( *_fit(c), c) for c in candidates), key=lambda t: t[2])
        a, b, r2, h0 = best
    else:
        a, b, r2 = _fit(float(h0))

    if not np.isfinite(a):
        raise ValueError("rating-curve fit failed; check the level/discharge pairing")

    logger.info(
        "rating curve %s: Q = %.4f (h - %.3f)^%.3f  (n=%d, R2=%.3f)",
        station or "?", a, h0, b, h.size, r2,
    )
    return RatingCurve(
        a=a, b=b, h0=float(h0), station=station, n_points=int(h.size), r2=float(r2),
        h_min=float(h.min()), h_max=float(h.max()),
    )


def level_to_discharge(level: pd.Series, curve: RatingCurve) -> pd.DataFrame:
    """Apply a rating curve, keeping the extrapolation flag alongside."""
    q = curve(level.to_numpy(dtype=float))
    flag = curve.extrapolation_flag(level.to_numpy(dtype=float))
    out = pd.DataFrame({"q_m3s": q, "extrapolated": flag}, index=level.index)
    pct = 100.0 * float(np.nanmean(flag))
    if pct > 5:
        logger.warning(
            "%s: %.1f%% of days lie outside the fitted stage range -- peak discharges "
            "are extrapolated", curve.station or "?", pct,
        )
    return out


# ---------------------------------------------------------------------------
# quality control -- the paper's regional consistency check
# ---------------------------------------------------------------------------


def regional_consistency_check(
    wide: pd.DataFrame,
    catalog: pd.DataFrame,
    radius_km: float = 100.0,
    z_threshold: float = 4.0,
    min_neighbours: int = 2,
) -> pd.DataFrame:
    """Flag extreme values that neighbouring stations do not corroborate.

    This reproduces the paper's decision procedure. They found a 60 mm rainfall
    day driving a 744 mg/L SSC peak, checked whether nearby stations saw the same
    event, and concluded the extremes were real and must be **kept**, not
    discarded. That conclusion is load-bearing: throwing out the extremes would
    have made the peak-focused calibration impossible.

    So this function deliberately does not delete anything. It returns a table of
    candidate outliers with a ``corroborated`` column, for a human to inspect.

    Returns one row per flagged (date, station).
    """
    from ..preprocess.forcing import haversine_km

    codes = [c for c in wide.columns if c in set(catalog["code"])]
    if len(codes) < min_neighbours + 1:
        raise ValueError(
            f"only {len(codes)} of {wide.shape[1]} columns match the catalogue; "
            "check that column names are station codes"
        )

    meta = catalog.set_index("code").loc[codes]
    dist = haversine_km(
        meta["lon"].to_numpy()[:, None], meta["lat"].to_numpy()[:, None],
        meta["lon"].to_numpy()[None, :], meta["lat"].to_numpy()[None, :],
    )
    neighbours = {
        code: [codes[j] for j in np.flatnonzero((dist[i] <= radius_km) & (dist[i] > 0))]
        for i, code in enumerate(codes)
    }

    sub = wide[codes]
    mu = sub.mean()
    sd = sub.std().replace(0, np.nan)
    z = (sub - mu) / sd

    rows = []
    for code in codes:
        flagged = z.index[(z[code] > z_threshold).fillna(False)]
        nb = neighbours[code]
        for date in flagged:
            if not nb:
                corroborated = None
                nb_max_z = np.nan
            else:
                nb_z = z.loc[date, nb].dropna()
                nb_max_z = float(nb_z.max()) if not nb_z.empty else np.nan
                corroborated = bool(
                    (nb_z > 0.5 * z_threshold).sum() >= min(min_neighbours, len(nb_z))
                )
            rows.append({
                "date": date,
                "station": code,
                "value": float(sub.loc[date, code]),
                "z_score": float(z.loc[date, code]),
                "n_neighbours": len(nb),
                "neighbour_max_z": nb_max_z,
                "corroborated": corroborated,
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        n_corr = int((out["corroborated"] == True).sum())  # noqa: E712
        logger.info(
            "regional consistency: %d extreme values flagged, %d corroborated by "
            "neighbours (keep those -- see Fagundes et al. 2026, sec. 3.1.3)",
            len(out), n_corr,
        )
    return out


def completeness_report(wide: pd.DataFrame) -> pd.DataFrame:
    """Per-station data completeness and the longest gap.

    Run this before choosing calibration stations. A station that is 40% complete
    over 2016-2017 cannot support a daily sediment calibration.
    """
    rows = []
    for col in wide.columns:
        s = wide[col]
        present = s.notna()
        # Longest run of consecutive missing days.
        gap = 0
        longest = 0
        for ok in present.to_numpy():
            gap = 0 if ok else gap + 1
            longest = max(longest, gap)
        rows.append({
            "station": col,
            "n_days": int(len(s)),
            "n_present": int(present.sum()),
            "completeness": float(present.mean()),
            "longest_gap_days": int(longest),
            "first": s.first_valid_index(),
            "last": s.last_valid_index(),
            "mean": float(s.mean()) if present.any() else np.nan,
            "max": float(s.max()) if present.any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values("completeness", ascending=False)


# ---------------------------------------------------------------------------
# formal data request
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# DHIME  (dhime.ideam.gov.co)
# ---------------------------------------------------------------------------
#
# DHIME is IDEAM's self-service download portal, and -- unlike the datos.gov.co
# API -- it DOES publish discharge and suspended sediment:
#
#     Caudal                                  discharge          m3/s
#     Concentracion media de sedimentos       depth-averaged SSC kg/m3
#     Concentracion superficial de sedimentos surface SSC        kg/m3
#     Transporte de sedimentos                sediment load      kt/day
#     Nivel, Precipitacion, and the full meteorological set
#
# Export format (verified against a real download, 2026-07):
#
#     CodigoEstacion,NombreEstacion,Variable,Parametro,Fecha,Unidad,Valor,NivelAprobacion
#     25027200,LAS VARAS - AUT [25027200],CM,Concentración media diaria en Kg/m3,
#         1979-01-01 00:00,Kg/m3,0.327,Preliminar
#
# Two things that matter:
#
# 1. UNITS. Sediment concentration is in **kg/m3**, not mg/L. 1 kg/m3 = 1000 mg/L,
#    so a raw value of 0.327 means 327 mg/L. Skipping this conversion is a silent
#    factor-1000 error that leaves every plot looking plausible.
#
# 2. NivelAprobacion. Values are flagged "Preliminar" or "Definitivo".
#    Preliminary data has not been through IDEAM's full QC. Keep it (dropping it
#    can empty a station entirely) but track the proportion and report it.

DHIME_UNIT_TO_MG_L = {
    "kg/m3": 1000.0,      # 1 kg/m3 = 1000 mg/L
    "g/m3": 1.0,          # 1 g/m3  = 1 mg/L
    "mg/l": 1.0,
    "g/l": 1000.0,
}

DHIME_VARIABLE_HINTS = {
    "CM": "ssc_mean_mg_l",        # concentracion media (depth-averaged)
    "CS": "ssc_surface_mg_l",     # concentracion superficial
    "QL": "q_m3s",                # caudal liquido
    "TS": "sediment_load_t_day",  # transporte de sedimentos
    "NV": "level_m",
    "PT": "precip_mm",
}


def load_dhime_csv(
    path: str | Path,
    convert_to_mg_l: bool = True,
) -> pd.DataFrame:
    """Parse a DHIME export into a tidy long frame.

    Returns columns ``station, name, variable, parameter, datetime, value, unit,
    approval``. Sediment concentrations are converted to mg/L when
    ``convert_to_mg_l`` (the default) -- see the unit note above.

    Handles a directory as well as a single file, concatenating every ``*.csv``
    inside it, which is what you want after queuing several variables and
    departments in the portal's download basket.
    """
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no DHIME CSV files found at {path}")

    frames = []
    for f in files:
        raw = pd.read_csv(f, low_memory=False)
        missing = {"CodigoEstacion", "Fecha", "Valor"} - set(raw.columns)
        if missing:
            logger.warning("%s is not a DHIME export (missing %s); skipped", f.name, missing)
            continue
        raw["__source"] = f.name
        frames.append(raw)

    if not frames:
        raise ValueError(f"none of the files at {path} look like DHIME exports")

    df = pd.concat(frames, ignore_index=True)

    out = pd.DataFrame({
        # Zero-pad to 10 digits so DHIME codes join to the datos.gov.co catalogue.
        "station": df["CodigoEstacion"].astype(str).str.strip().str.zfill(10),
        "name": df.get("NombreEstacion", pd.Series(dtype=str)).astype(str).str.strip(),
        "variable": df.get("Variable", pd.Series(dtype=str)).astype(str).str.strip(),
        "parameter": df.get("Parametro", pd.Series(dtype=str)).astype(str).str.strip(),
        "datetime": pd.to_datetime(df["Fecha"], errors="coerce"),
        "value": pd.to_numeric(df["Valor"], errors="coerce"),
        "unit": df.get("Unidad", pd.Series(dtype=str)).astype(str).str.strip(),
        "approval": df.get("NivelAprobacion", pd.Series(dtype=str)).astype(str).str.strip(),
        "source_file": df["__source"],
    })

    n_bad = int(out["datetime"].isna().sum() + out["value"].isna().sum())
    if n_bad:
        logger.info("dropping %d rows with unparseable date or value", n_bad)
    out = out.dropna(subset=["datetime", "value"])

    if convert_to_mg_l:
        factors = out["unit"].str.lower().map(DHIME_UNIT_TO_MG_L)
        is_conc = out["variable"].str.upper().isin(("CM", "CS")) | out[
            "parameter"
        ].str.contains("oncentraci", case=False, na=False)
        converted = is_conc & factors.notna()
        if converted.any():
            out.loc[converted, "value"] = out.loc[converted, "value"] * factors[converted]
            out.loc[converted, "unit"] = "mg/L"
            logger.info(
                "converted %d concentration values to mg/L (range %.1f-%.1f)",
                int(converted.sum()),
                out.loc[converted, "value"].min(), out.loc[converted, "value"].max(),
            )
        unknown = is_conc & factors.isna()
        if unknown.any():
            # Refuse to guess: an unrecognised concentration unit must be seen by a
            # human, not silently passed through at 1:1.
            raise ValueError(
                "unrecognised concentration units, cannot convert safely: "
                f"{sorted(out.loc[unknown, 'unit'].unique())}. Add them to "
                "DHIME_UNIT_TO_MG_L."
            )

    prelim = (out["approval"].str.lower() == "preliminar").mean() if len(out) else 0.0
    logger.info(
        "DHIME: %d records, %d station(s), %s .. %s, %.0f%% preliminary",
        len(out), out["station"].nunique(),
        out["datetime"].min().date(), out["datetime"].max().date(), 100 * prelim,
    )
    return out.sort_values(["station", "variable", "datetime"]).reset_index(drop=True)


def dhime_to_daily(long_df: pd.DataFrame, variable: str | None = None) -> pd.DataFrame:
    """Pivot a DHIME long frame to a daily ``(date x station)`` wide frame.

    DHIME's "media diaria" parameters are already daily, so this is a reshape
    rather than an aggregation; duplicates (same station, same day) are averaged
    and counted.
    """
    df = long_df
    if variable is not None:
        df = df[df["variable"].str.upper() == variable.upper()]
        if df.empty:
            raise ValueError(
                f"no records for variable {variable!r}; present: "
                f"{sorted(long_df['variable'].unique())}"
            )

    df = df.assign(date=df["datetime"].dt.floor("D"))
    dupes = int(df.duplicated(["station", "date"]).sum())
    if dupes:
        logger.info("averaging %d duplicate station-day records", dupes)

    wide = df.groupby(["date", "station"])["value"].mean().unstack("station").sort_index()
    wide.index.name = "date"
    return wide


def dhime_coverage(long_df: pd.DataFrame) -> pd.DataFrame:
    """Per-station, per-variable coverage summary.

    This is the table that decides which stations can anchor a calibration.
    ``n_2016_2017`` is the column to look at first: a station with a long record
    that stops in the 1980s cannot validate a 2016-2017 simulation, however good
    the historical data is.
    """
    rows = []
    for (station, variable), g in long_df.groupby(["station", "variable"]):
        target = g[(g["datetime"] >= "2016-01-01") & (g["datetime"] <= "2017-12-31")]
        span_days = max((g["datetime"].max() - g["datetime"].min()).days, 1)
        rows.append({
            "station": station,
            "name": g["name"].iloc[0],
            "variable": variable,
            "parameter": g["parameter"].iloc[0][:44],
            "unit": g["unit"].iloc[0],
            "n_records": len(g),
            "first": g["datetime"].min().date(),
            "last": g["datetime"].max().date(),
            "density_pct": round(100.0 * len(g) / span_days, 1),
            "n_2016_2017": len(target),
            "mean": round(float(g["value"].mean()), 3),
            "max": round(float(g["value"].max()), 3),
            "pct_preliminary": round(
                100.0 * (g["approval"].str.lower() == "preliminar").mean(), 0
            ),
        })
    return (
        pd.DataFrame(rows)
        .sort_values(["n_2016_2017", "n_records"], ascending=False)
        .reset_index(drop=True)
    )


def sediment_data_request_template(
    station_codes: list[str],
    station_names: list[str] | None = None,
    start: str = "1990-01-01",
    end: str = "2018-12-31",
    requester: str = "",
    institution: str = "",
) -> str:
    """Generate the Spanish-language data request to submit to IDEAM.

    Submit this at https://atencionciudadano.ideam.gov.co/ as a "peticion de
    informacion". Ask for the historical record, not just 2016-2017: the paper
    calibrated on 1990-2014 and only *ran* the model over the event years, and
    the same split is what makes a peak-focused calibration possible here.

    Request the rating curves too -- without them the open level series cannot
    be converted to discharge.
    """
    names = station_names or ["" for _ in station_codes]
    if len(names) != len(station_codes):
        raise ValueError("station_names must be the same length as station_codes")

    listing = "\n".join(
        f"   - {code}" + (f"  ({name})" if name else "")
        for code, name in zip(station_codes, names, strict=True)
    )

    return f"""\
Asunto: Solicitud de informacion hidrosedimentologica - cuenca Magdalena-Cauca

Respetados senores IDEAM,

En el marco de un estudio de modelacion de transporte de sedimentos en
suspension en la cuenca del rio Magdalena (periodo de analisis 2016-2017, con
calibracion sobre el registro historico), solicitamos respetuosamente la
siguiente informacion para las estaciones listadas al final:

1. Concentracion de sedimentos en suspension (mg/L), resolucion diaria o la
   mayor disponible, para el periodo {start} a {end}.

2. Transporte de sedimentos en suspension (t/dia), si se encuentra disponible.

3. Caudales liquidos medios diarios (m3/s) para el mismo periodo. Notamos que
   el portal de datos abiertos publica unicamente niveles, no caudales.

4. Curvas de calibracion (curvas de gasto) nivel-caudal vigentes para el
   periodo solicitado, incluyendo los tramos de validez y las fechas de
   revision, con el fin de convertir correctamente los niveles publicados.

5. Aforos solidos y liquidos puntuales (mediciones directas), con fecha,
   nivel y caudal asociados.

6. Granulometria del material en suspension y de fondo, si esta disponible.

Estaciones solicitadas:
{listing}

Periodo: {start} a {end}
Formato preferido: CSV o Excel, un archivo por estacion y variable.

La informacion sera empleada exclusivamente con fines academicos y de
investigacion, y el IDEAM sera citado como fuente en todos los productos
derivados.

Agradecemos su atencion.

Solicitante: {requester or "[nombre]"}
Institucion: {institution or "[institucion]"}
"""


def save_request(text: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    logger.info("data request written to %s -- submit it at %s", path,
                "https://atencionciudadano.ideam.gov.co/")
    return path
