"""River-network topology and channel/floodplain geometry.

The MGB family works on a *unit-catchment* graph: one river reach per unit
catchment, each draining to exactly one downstream reach (a tree). This module
holds that topology plus the geometry every downstream module needs, and
provides the topological ordering the routing and advection solvers march
along.

Built by :mod:`mgbsed.preprocess.terrain` from a DEM and persisted as a
GeoPackage + NetCDF pair; loaded here with :meth:`RiverNetwork.from_files`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils import batch_interp

GRAVITY = 9.81


@dataclass
class RiverNetwork:
    """Immutable description of the unit-catchment river network.

    Arrays are all length ``n`` (number of unit catchments) and indexed by the
    *internal* catchment index 0..n-1, not by the original catchment id.

    Attributes
    ----------
    ids
        Original unit-catchment identifiers (for joining back to GIS layers).
    downstream
        Internal index of the receiving catchment; ``-1`` at the outlet.
    area_m2
        Incremental (own) catchment area.
    upstream_area_m2
        Cumulative drainage area at the reach outlet.
    length_m
        Reach length.
    slope
        Reach bed slope [m/m], floored to avoid division by zero.
    bed_elevation_m
        Elevation of the reach bed at its downstream end.
    width_m, depth_m
        Bankfull channel geometry (hydraulic-geometry relations, see
        :func:`hydraulic_geometry`).
    manning
        Manning roughness per reach.
    subbasin
        Sub-basin key per reach, for the event accounting tables.
    """

    ids: np.ndarray
    downstream: np.ndarray
    area_m2: np.ndarray
    upstream_area_m2: np.ndarray
    length_m: np.ndarray
    slope: np.ndarray
    bed_elevation_m: np.ndarray
    width_m: np.ndarray
    depth_m: np.ndarray
    manning: np.ndarray
    subbasin: np.ndarray | None = None
    # Level-volume-area curve for floodplain storage, shape (n, n_levels)
    fp_level_m: np.ndarray | None = None
    fp_volume_m3: np.ndarray | None = None
    fp_area_m2: np.ndarray | None = None

    # -- validation --------------------------------------------------------

    def __post_init__(self) -> None:
        n = self.ids.size
        for name in ("downstream", "area_m2", "upstream_area_m2", "length_m",
                     "slope", "bed_elevation_m", "width_m", "depth_m", "manning"):
            arr = getattr(self, name)
            if arr.size != n:
                raise ValueError(f"RiverNetwork.{name} has size {arr.size}, expected {n}")

        if np.any(self.downstream >= n):
            raise ValueError("downstream index out of range")
        if np.any((self.downstream < 0) & (self.downstream != -1)):
            raise ValueError("downstream must be a valid index or -1 for the outlet")
        if not np.any(self.downstream == -1):
            raise ValueError("network has no outlet (no downstream == -1)")
        if np.any(self.length_m <= 0):
            raise ValueError("reach lengths must be positive")

        self.slope = np.maximum(self.slope, 1e-5)
        self._order = self._topological_order()

    @property
    def n(self) -> int:
        return int(self.ids.size)

    @property
    def outlets(self) -> np.ndarray:
        return np.flatnonzero(self.downstream == -1)

    @property
    def order(self) -> np.ndarray:
        """Upstream-to-downstream ordering (headwaters first).

        Marching along this order lets an explicit solver propagate an inflow
        through many reaches within one step, which is what keeps the sediment
        advection from smearing.
        """
        return self._order

    def _topological_order(self) -> np.ndarray:
        """Kahn's algorithm; raises if the network contains a cycle."""
        n = self.n
        in_degree = np.zeros(n, dtype=np.int64)
        for i in range(n):
            d = int(self.downstream[i])
            if d >= 0:
                in_degree[d] += 1

        queue = list(np.flatnonzero(in_degree == 0))
        order: list[int] = []
        while queue:
            i = queue.pop()
            order.append(i)
            d = int(self.downstream[i])
            if d >= 0:
                in_degree[d] -= 1
                if in_degree[d] == 0:
                    queue.append(d)

        if len(order) != n:
            stuck = np.flatnonzero(in_degree > 0)
            raise ValueError(
                f"river network is not a DAG: {len(order)}/{n} reaches ordered; "
                f"cycle involves catchment ids {self.ids[stuck][:10].tolist()}"
            )
        return np.asarray(order, dtype=np.int64)

    def upstream_of(self) -> list[np.ndarray]:
        """For each reach, the internal indices of its immediate contributors."""
        contributors: list[list[int]] = [[] for _ in range(self.n)]
        for i in range(self.n):
            d = int(self.downstream[i])
            if d >= 0:
                contributors[d].append(i)
        return [np.asarray(c, dtype=np.int64) for c in contributors]

    # -- geometry helpers --------------------------------------------------

    @property
    def has_floodplain(self) -> bool:
        return self.fp_level_m is not None and self.fp_volume_m3 is not None

    def cross_section_area(self, depth_m: np.ndarray) -> np.ndarray:
        """Conveying flow area [m2].

        Without a floodplain table the channel is a prismatic rectangle of
        unbounded height, ``W * h``. With a table, the section is ``W * h`` up to
        bankfull plus ``(W_flood - W) * (h - h_bankfull)`` above it, where
        ``W_flood`` comes from the level-area curve.

        The area must *not* saturate at bankfull: it is used for the Manning
        discharge at the outlet boundary, and a saturating area caps the outflow
        at bankfull capacity, so water piles up behind a phantom weir and the
        basin never reaches steady state. It must also stay consistent with
        :meth:`volume_to_depth`, which does not saturate either.
        """
        h = np.maximum(np.asarray(depth_m, dtype=float), 0.0)

        if not self.has_floodplain:
            return self.width_m * h

        h_channel = np.minimum(h, self.depth_m)
        area = self.width_m * h_channel

        extra_depth = np.maximum(h - self.depth_m, 0.0)
        fp_width = np.maximum(self.floodplain_width(h) - self.width_m, 0.0)
        return area + fp_width * extra_depth

    def wetted_perimeter(self, depth_m: np.ndarray) -> np.ndarray:
        """Wetted perimeter [m].

        Above bankfull the extra perimeter is the inundated width, not twice the
        overbank depth: floodplain flow is a wide, shallow sheet.
        """
        h = np.maximum(np.asarray(depth_m, dtype=float), 0.0)
        if not self.has_floodplain:
            return self.width_m + 2.0 * h

        h_channel = np.minimum(h, self.depth_m)
        p = self.width_m + 2.0 * h_channel
        over = h > self.depth_m
        fp_width = np.maximum(self.floodplain_width(h) - self.width_m, 0.0)
        return p + np.where(over, fp_width, 0.0)

    def hydraulic_radius(self, depth_m: np.ndarray) -> np.ndarray:
        a = self.cross_section_area(depth_m)
        p = np.maximum(self.wetted_perimeter(depth_m), 1e-6)
        return a / p

    def floodplain_width(self, depth_m: np.ndarray) -> np.ndarray:
        """Inundated width [m] from the level-area curve."""
        if not self.has_floodplain:
            return np.broadcast_to(self.width_m, np.shape(depth_m)).copy()
        h = np.asarray(depth_m, dtype=float)
        area = batch_interp(h, self.fp_level_m, self.fp_area_m2)
        return np.maximum(area / self.length_m, self.width_m)

    def volume_to_depth(self, volume_m3: np.ndarray) -> np.ndarray:
        """Invert the storage-depth relation.

        Uses the tabulated level-volume curve when available, otherwise the
        prismatic channel relation. Monotone, so no iteration is needed.
        """
        v = np.maximum(np.asarray(volume_m3, dtype=float), 0.0)
        if not self.has_floodplain:
            return v / np.maximum(self.width_m * self.length_m, 1e-6)
        return np.maximum(batch_interp(v, self.fp_volume_m3, self.fp_level_m), 0.0)

    def depth_to_volume(self, depth_m: np.ndarray) -> np.ndarray:
        h = np.maximum(np.asarray(depth_m, dtype=float), 0.0)
        if not self.has_floodplain:
            return h * self.width_m * self.length_m
        return np.maximum(batch_interp(h, self.fp_level_m, self.fp_volume_m3), 0.0)

    def water_surface_elevation(self, depth_m: np.ndarray) -> np.ndarray:
        return self.bed_elevation_m + np.maximum(np.asarray(depth_m, dtype=float), 0.0)

    def flooded_area_m2(self, depth_m: np.ndarray) -> np.ndarray:
        """Inundated area per reach [m2] -- the model's flood-extent output."""
        h = np.asarray(depth_m, dtype=float)
        channel_area = self.width_m * self.length_m
        if not self.has_floodplain:
            return np.broadcast_to(channel_area, h.shape).copy()
        area = batch_interp(h, self.fp_level_m, self.fp_area_m2)
        return np.maximum(area, channel_area)

    def channel_volume_m3(self) -> np.ndarray:
        """Bankfull channel storage -- the reference volume for concentrations."""
        return self.width_m * self.depth_m * self.length_m

    def max_stable_dt(self, depth_m: np.ndarray, cfl: float = 0.5) -> float:
        """Courant limit for the local-inertial scheme (Bates et al. 2010).

            dt <= cfl * dx / sqrt(g * h)

        Returns the global minimum over wet reaches.
        """
        h = np.maximum(np.asarray(depth_m, dtype=float), 1e-3)
        dt = cfl * self.length_m / np.sqrt(GRAVITY * h)
        return float(np.min(dt))

    # -- IO ----------------------------------------------------------------

    def to_netcdf(self, path: str | Path) -> Path:
        import xarray as xr

        data = {
            "downstream": ("reach", self.downstream),
            "area_m2": ("reach", self.area_m2),
            "upstream_area_m2": ("reach", self.upstream_area_m2),
            "length_m": ("reach", self.length_m),
            "slope": ("reach", self.slope),
            "bed_elevation_m": ("reach", self.bed_elevation_m),
            "width_m": ("reach", self.width_m),
            "depth_m": ("reach", self.depth_m),
            "manning": ("reach", self.manning),
        }
        if self.subbasin is not None:
            data["subbasin"] = ("reach", self.subbasin.astype("U32"))
        for name, arr in (("fp_level_m", self.fp_level_m),
                         ("fp_volume_m3", self.fp_volume_m3),
                         ("fp_area_m2", self.fp_area_m2)):
            if arr is not None:
                data[name] = (("reach", "level"), arr)

        ds = xr.Dataset(data, coords={"reach": self.ids})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(path)
        return path

    @classmethod
    def from_files(cls, path: str | Path) -> RiverNetwork:
        import xarray as xr

        with xr.open_dataset(path) as ds:
            kwargs = dict(
                ids=ds["reach"].values,
                downstream=ds["downstream"].values.astype(np.int64),
                area_m2=ds["area_m2"].values,
                upstream_area_m2=ds["upstream_area_m2"].values,
                length_m=ds["length_m"].values,
                slope=ds["slope"].values,
                bed_elevation_m=ds["bed_elevation_m"].values,
                width_m=ds["width_m"].values,
                depth_m=ds["depth_m"].values,
                manning=ds["manning"].values,
            )
            if "subbasin" in ds:
                kwargs["subbasin"] = ds["subbasin"].values.astype(str)
            for name in ("fp_level_m", "fp_volume_m3", "fp_area_m2"):
                if name in ds:
                    kwargs[name] = ds[name].values
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# hydraulic geometry
# ---------------------------------------------------------------------------


def hydraulic_geometry(
    upstream_area_km2: np.ndarray,
    width_coef: float = 3.10,
    width_exp: float = 0.45,
    depth_coef: float = 0.30,
    depth_exp: float = 0.32,
) -> tuple[np.ndarray, np.ndarray]:
    """Bankfull width and depth from drainage area (downstream hydraulic geometry).

        W = a * A^b        H = c * A^d

    ``upstream_area_km2`` is in SQUARE KILOMETRES, not m2. Passing m2 inflates
    width by ~500x and depth by ~80x, which is easy to miss because the routing
    still runs -- it just runs on a channel a hundred metres deep.

    MGB derives these from measured cross-sections where available and falls
    back to regional relations elsewhere. The defaults target the Magdalena main
    stem: W ~ 890 m, H ~ 16 m at Calamar (A ~ 257,000 km2). ``width_coef`` was
    0.95, which gave only ~260 m there -- a factor of 3.4 too narrow, and width
    enters the sediment concentration linearly, so it biased SSC high by the same
    factor. Refit both the moment IDEAM cross-section data is in hand.

    Returns ``(width_m, depth_m)``.
    """
    a = np.maximum(np.asarray(upstream_area_km2, dtype=float), 1.0)
    # No terrestrial basin has a 10 million km2 drainage area (the Amazon, the
    # largest, is ~6.3M). A value above that means m2 was passed for km2.
    if float(np.max(a)) > 1e7:
        raise ValueError(
            f"max upstream area is {np.max(a):.3g}, which exceeds any real basin. "
            "hydraulic_geometry expects SQUARE KILOMETRES -- divide m2 by 1e6."
        )
    width = width_coef * np.power(a, width_exp)
    depth = depth_coef * np.power(a, depth_exp)
    return np.maximum(width, 2.0), np.maximum(depth, 0.5)


def kirpich_time_of_concentration(
    length_m: np.ndarray,
    slope: np.ndarray,
) -> np.ndarray:
    """Kirpich time of concentration [s].

        tc = 3.989 * L^0.77 * S^-0.385      (L in km, tc in minutes)

    Used both for the surface reservoir residence time and for the MUSLE peak
    runoff rate.
    """
    length_km = np.maximum(np.asarray(length_m, dtype=float), 1.0) / 1000.0
    s = np.maximum(np.asarray(slope, dtype=float), 1e-5)
    tc_minutes = 3.989 * np.power(length_km, 0.77) * np.power(s, -0.385)
    return np.maximum(tc_minutes, 1.0) * 60.0


def reservoir_residence_times(
    network: RiverNetwork,
    cs: float = 12.0,
    ci: float = 90.0,
    cb_hours: float = 2500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residence times [s] of the three linear reservoirs per unit catchment.

    Surface and subsurface times scale with the Kirpich time of concentration
    (so steep headwaters respond faster, which is exactly the behaviour the
    paper's calibration strategy leans on); groundwater is basin-uniform.
    """
    tc = kirpich_time_of_concentration(network.length_m, network.slope)
    tks = np.maximum(cs * tc, 60.0)
    tki = np.maximum(ci * tc, 3600.0)
    tkb = np.full(network.n, cb_hours * 3600.0, dtype=float)
    return tks, tki, tkb
