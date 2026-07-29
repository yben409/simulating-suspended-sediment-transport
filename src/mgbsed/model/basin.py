"""The static, precomputed description of a basin that the simulator consumes.

Everything in :class:`BasinData` is produced once by :mod:`mgbsed.preprocess`
and then held fixed for every simulation and every calibration iteration. It is
deliberately separate from :class:`~mgbsed.model.network.RiverNetwork` (pure
topology/geometry) and from the HRU parameters (which the calibrator perturbs).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .network import RiverNetwork, reservoir_residence_times


@dataclass
class BasinData:
    """Static per-catchment and per-(catchment, HRU) fields.

    Attributes
    ----------
    network
        Reach topology and geometry.
    hru_fraction
        ``(n_cat, n_hru)`` area fraction of each HRU inside each unit catchment.
        Rows sum to 1.
    k_factor
        ``(n_cat, n_hru)`` MUSLE soil erodibility.
    ls2d
        ``(n_cat,)`` **mean** topographic factor -- the dimensionless O(1-30)
        multiplier in MUSLE Eq. (1).
    ls2d_trigger
        ``(n_cat,)`` **summed** topographic factor, the aggregate the erosion
        trigger thresholds are stated against (the paper's Table 1 uses values
        of 40,000-300,000). Defaults to ``ls2d`` if not supplied, in which case
        the trigger thresholds must be on the same scale as the mean.

        These must stay distinct. Using the sum in Eq. (1) double-counts area --
        the yield already scales with area through ``(Qsur*qpeak*A)`` -- and
        inflates the sediment budget by three or four orders of magnitude.
    clay_fraction, silt_fraction
        ``(n_cat, n_hru)`` particle-size split of the eroded material.
    tconc_s
        ``(n_cat,)`` time of concentration, for the MUSLE peak runoff rate.
    tks_s, tki_s, tkb_s
        ``(n_cat,)`` linear-reservoir residence times.
    centroid_lon, centroid_lat
        ``(n_cat,)`` used by the IDW precipitation interpolation.
    subbasin
        ``(n_cat,)`` sub-basin key strings, for trigger scoping and reporting.
    station_reach
        Map of gauge code -> internal reach index, so observed and simulated
        series can be compared without repeating a spatial join.
    """

    network: RiverNetwork
    hru_fraction: np.ndarray
    k_factor: np.ndarray
    ls2d: np.ndarray
    clay_fraction: np.ndarray
    silt_fraction: np.ndarray
    tconc_s: np.ndarray
    tks_s: np.ndarray
    tki_s: np.ndarray
    tkb_s: np.ndarray
    centroid_lon: np.ndarray
    centroid_lat: np.ndarray
    subbasin: np.ndarray | None = None
    station_reach: dict[str, int] | None = None
    ls2d_trigger: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = self.network.n
        n_hru = self.hru_fraction.shape[1]

        if self.ls2d_trigger is None:
            self.ls2d_trigger = self.ls2d.copy()
        elif np.shape(self.ls2d_trigger) != (n,):
            raise ValueError(f"ls2d_trigger must be ({n},), got {np.shape(self.ls2d_trigger)}")

        if self.hru_fraction.shape != (n, n_hru):
            raise ValueError(f"hru_fraction must be (n_cat, n_hru), got {self.hru_fraction.shape}")
        for name in ("k_factor", "clay_fraction", "silt_fraction"):
            arr = getattr(self, name)
            if arr.shape != (n, n_hru):
                raise ValueError(f"{name} must be {(n, n_hru)}, got {arr.shape}")
        for name in ("ls2d", "tconc_s", "tks_s", "tki_s", "tkb_s",
                     "centroid_lon", "centroid_lat"):
            arr = getattr(self, name)
            if arr.shape != (n,):
                raise ValueError(f"{name} must be ({n},), got {arr.shape}")

        row_sums = self.hru_fraction.sum(axis=1)
        bad = np.abs(row_sums - 1.0) > 1e-3
        if np.any(bad):
            # Renormalising silently would hide a preprocessing failure (e.g. a
            # land-cover raster that does not cover the whole basin), so be loud.
            raise ValueError(
                f"hru_fraction rows must sum to 1; {bad.sum()} catchment(s) fail, "
                f"worst deviation {np.abs(row_sums - 1.0).max():.4f} at internal "
                f"index {int(np.argmax(np.abs(row_sums - 1.0)))}"
            )
        if np.any(self.ls2d < 0):
            raise ValueError("ls2d must be non-negative")
        # A "mean" LS2D far outside the classical USLE range almost always means
        # a summed aggregate was passed by mistake -- the exact error that
        # silently multiplies the sediment budget by ~1000.
        if float(np.median(self.ls2d)) > 200.0:
            raise ValueError(
                f"median ls2d is {np.median(self.ls2d):.0f}, far above the classical "
                "USLE LS range of O(1-30). This field must be the AREA-MEAN LS2D that "
                "multiplies MUSLE Eq. (1); pass the summed aggregate as ls2d_trigger "
                "instead. See mgbsed.model.musle.aggregate_ls_to_catchments."
            )

    @property
    def n_cat(self) -> int:
        return self.network.n

    @property
    def n_hru(self) -> int:
        return int(self.hru_fraction.shape[1])

    @property
    def area_m2(self) -> np.ndarray:
        return self.network.area_m2

    @property
    def area_km2(self) -> np.ndarray:
        return self.network.area_m2 * 1e-6

    def hru_area_m2(self) -> np.ndarray:
        """``(n_cat, n_hru)`` absolute HRU areas."""
        return self.area_m2[:, None] * self.hru_fraction

    def reach_of(self, station_code: str) -> int:
        if not self.station_reach or station_code not in self.station_reach:
            raise KeyError(
                f"station {station_code!r} is not mapped to a reach; run "
                "scripts/03_build_basin.py to rebuild the station->reach mapping"
            )
        return int(self.station_reach[station_code])

    def total_area_km2(self) -> float:
        return float(self.area_km2.sum())

    def refresh_residence_times(self, cs: float, ci: float, cb_hours: float) -> None:
        """Recompute reservoir residence times -- called by the calibrator."""
        self.tks_s, self.tki_s, self.tkb_s = reservoir_residence_times(
            self.network, cs=cs, ci=ci, cb_hours=cb_hours
        )

    # -- IO ----------------------------------------------------------------

    def to_netcdf(self, path: str | Path) -> Path:
        import xarray as xr

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "hru_fraction": (("reach", "hru"), self.hru_fraction),
            "k_factor": (("reach", "hru"), self.k_factor),
            "clay_fraction": (("reach", "hru"), self.clay_fraction),
            "silt_fraction": (("reach", "hru"), self.silt_fraction),
            "ls2d": ("reach", self.ls2d),
            "tconc_s": ("reach", self.tconc_s),
            "tks_s": ("reach", self.tks_s),
            "tki_s": ("reach", self.tki_s),
            "tkb_s": ("reach", self.tkb_s),
            "centroid_lon": ("reach", self.centroid_lon),
            "centroid_lat": ("reach", self.centroid_lat),
        }
        if self.subbasin is not None:
            data["subbasin"] = ("reach", self.subbasin.astype("U32"))

        ds = xr.Dataset(
            data,
            coords={
                "reach": self.network.ids,
                "hru": np.arange(self.n_hru) + 1,
            },
        )
        if self.station_reach:
            ds.attrs["station_reach"] = ";".join(
                f"{k}={v}" for k, v in self.station_reach.items()
            )
        ds.to_netcdf(path)
        return path

    @classmethod
    def from_netcdf(cls, path: str | Path, network: RiverNetwork) -> BasinData:
        import xarray as xr

        with xr.open_dataset(path) as ds:
            station_reach: dict[str, int] = {}
            if "station_reach" in ds.attrs:
                for pair in str(ds.attrs["station_reach"]).split(";"):
                    if "=" in pair:
                        k, v = pair.split("=", 1)
                        station_reach[k] = int(v)

            return cls(
                network=network,
                hru_fraction=ds["hru_fraction"].values,
                k_factor=ds["k_factor"].values,
                ls2d=ds["ls2d"].values,
                clay_fraction=ds["clay_fraction"].values,
                silt_fraction=ds["silt_fraction"].values,
                tconc_s=ds["tconc_s"].values,
                tks_s=ds["tks_s"].values,
                tki_s=ds["tki_s"].values,
                tkb_s=ds["tkb_s"].values,
                centroid_lon=ds["centroid_lon"].values,
                centroid_lat=ds["centroid_lat"].values,
                subbasin=ds["subbasin"].values.astype(str) if "subbasin" in ds else None,
                station_reach=station_reach or None,
            )
