"""Conservation and correctness tests for the physics core.

These are the tests that matter for a mass-balance model: if water or sediment is
silently created or destroyed, every downstream number is wrong while still
looking plausible. Run them before trusting any output.

    pytest tests/ -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mgbsed.model import evapotranspiration as et
from mgbsed.model import musle as mu
from mgbsed.model import sediment as sd
from mgbsed.model import soil_water as sw
from mgbsed.model.network import (
    RiverNetwork,
    hydraulic_geometry,
    kirpich_time_of_concentration,
)
from mgbsed.model.routing import LocalInertialRouter, RoutingState
from mgbsed.utils import batch_interp, scatter_add, stokes_fall_velocity

MM_TO_M = 1e-3


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def hru_params() -> sw.HRUParameters:
    return sw.from_config({
        "hrus": [
            {"id": 1, "name": "forest", "wm": 900, "b": 0.10, "kbas": 3.0, "kint": 25.0,
             "xl": 0.67, "cap": 0.0, "wc": 0.10, "albedo": 0.13, "lai": 6.0,
             "z0": 1.5, "rs": 100.0, "c_musle": 0.0001},
            {"id": 2, "name": "pasture", "wm": 600, "b": 0.20, "kbas": 1.4, "kint": 11.0,
             "xl": 0.60, "cap": 0.8, "wc": 0.12, "albedo": 0.20, "lai": 2.5,
             "z0": 0.10, "rs": 70.0, "c_musle": 0.02},
            {"id": 3, "name": "crop", "wm": 380, "b": 0.35, "kbas": 0.9, "kint": 7.0,
             "xl": 0.60, "cap": 0.8, "wc": 0.10, "albedo": 0.22, "lai": 1.5,
             "z0": 0.05, "rs": 60.0, "c_musle": 0.10},
        ]
    })


@pytest.fixture
def network() -> RiverNetwork:
    """Small dendritic tree:  0,1 -> 2 ; 3,4 -> 5 ; 2,5 -> 6 (outlet)."""
    n = 7
    downstream = np.array([2, 2, 6, 5, 5, 6, -1], dtype=np.int64)
    area = np.array([100.0, 150.0, 5.0, 120.0, 80.0, 5.0, 5.0]) * 1e6
    upstream = np.array([100.0, 150.0, 255.0, 120.0, 80.0, 205.0, 465.0]) * 1e6
    width, depth = hydraulic_geometry(upstream * 1e-6)
    return RiverNetwork(
        ids=np.arange(n),
        downstream=downstream,
        area_m2=area,
        upstream_area_m2=upstream,
        length_m=np.full(n, 20_000.0),
        slope=np.array([0.010, 0.008, 0.003, 0.020, 0.015, 0.004, 0.0008]),
        bed_elevation_m=np.array([500.0, 480.0, 300.0, 600.0, 560.0, 320.0, 100.0]),
        width_m=width,
        depth_m=depth,
        manning=np.full(n, 0.030),
    )


@pytest.fixture
def sediment_classes() -> list[sd.SedimentClass]:
    return sd.SedimentClass.set_from_config({
        "classes": {"clay": {"diameter_mm": 0.001}, "silt": {"diameter_mm": 0.016}},
        "gamma": {"clay": 1.0, "silt": 1.0},
    })


# ---------------------------------------------------------------------------
# utils
# ---------------------------------------------------------------------------


class TestUtils:
    def test_batch_interp_matches_numpy_per_row(self):
        rng = np.random.default_rng(0)
        xp = np.cumsum(rng.random((20, 8)) + 0.1, axis=1)
        fp = np.cumsum(rng.random((20, 8)), axis=1)
        x = xp[:, 0] + rng.random(20) * (xp[:, -1] - xp[:, 0])

        expected = np.array([np.interp(x[i], xp[i], fp[i]) for i in range(20)])
        np.testing.assert_allclose(batch_interp(x, xp, fp), expected, rtol=1e-12)

    def test_batch_interp_clamps_instead_of_extrapolating(self):
        xp = np.array([[0.0, 1.0, 2.0]])
        fp = np.array([[10.0, 20.0, 30.0]])
        assert batch_interp(np.array([-5.0]), xp, fp)[0] == 10.0
        assert batch_interp(np.array([99.0]), xp, fp)[0] == 30.0

    def test_scatter_add_sums_repeated_indices(self):
        """A confluence has two tributaries writing to the same reach."""
        target = np.zeros(3)
        scatter_add(target, np.array([1, 1, 2]), np.array([5.0, 7.0, 2.0]))
        np.testing.assert_allclose(target, [0.0, 12.0, 2.0])

    def test_stokes_orders_particle_sizes(self):
        clay = stokes_fall_velocity(1e-6)
        silt = stokes_fall_velocity(16e-6)
        assert silt > clay
        # w_s scales with d^2, so a 16x diameter is a 256x velocity.
        assert np.isclose(silt / clay, 256.0, rtol=1e-6)


# ---------------------------------------------------------------------------
# evapotranspiration
# ---------------------------------------------------------------------------


class TestEvapotranspiration:
    def test_tropical_etp_in_plausible_range(self):
        etp = et.penman_monteith(
            t_air=np.array([27.0]), vapour_pressure=np.array([2.5]),
            pressure_kpa=np.array([101.0]), wind_speed=np.array([2.0]),
            solar_radiation=np.array([20.0]), albedo=np.array([0.15]),
            z0=np.array([0.1]), surface_resistance=np.array([70.0]),
        )
        assert 1.0 < etp[0] < 12.0

    def test_etp_never_negative(self):
        """Cold, humid, low-radiation conditions imply condensation, not negative ET."""
        etp = et.penman_monteith(
            t_air=np.array([2.0]), vapour_pressure=np.array([0.70]),
            pressure_kpa=np.array([101.0]), wind_speed=np.array([0.5]),
            solar_radiation=np.array([0.5]), albedo=np.array([0.2]),
            z0=np.array([0.1]), surface_resistance=np.array([200.0]),
        )
        assert etp[0] >= 0.0

    def test_higher_resistance_reduces_etp(self):
        kw = dict(
            t_air=np.array([25.0]), vapour_pressure=np.array([2.0]),
            pressure_kpa=np.array([101.0]), wind_speed=np.array([2.0]),
            solar_radiation=np.array([18.0]), albedo=np.array([0.15]),
            z0=np.array([0.1]),
        )
        assert (et.penman_monteith(surface_resistance=np.array([300.0]), **kw)[0]
                < et.penman_monteith(surface_resistance=np.array([50.0]), **kw)[0])

    def test_extraterrestrial_radiation_tropical(self):
        ra = et.extraterrestrial_radiation(np.array([180]), np.array([5.0]))
        assert 30.0 < ra[0] < 40.0


# ---------------------------------------------------------------------------
# surface runoff
# ---------------------------------------------------------------------------


class TestSurfaceRunoff:
    @pytest.mark.parametrize("w0", [0.0, 100.0, 250.0, 499.0, 500.0])
    @pytest.mark.parametrize("p", [0.0, 1.0, 25.0, 120.0, 600.0])
    def test_bounded_by_rainfall_and_overflow(self, w0, p):
        wm = np.array([[500.0]])
        d = sw.surface_runoff(np.array([[p]]), np.array([[w0]]), wm, np.array([[0.3]]))[0, 0]
        assert 0.0 <= d <= p + 1e-9, "runoff outside [0, P]"
        assert d >= p - (500.0 - w0) - 1e-6, "less runoff than pure overflow"

    def test_zero_rain_gives_zero_runoff(self):
        """The property that makes the Xinanjiang scheme mass conserving."""
        for w0 in (0.0, 123.0, 499.9):
            d = sw.surface_runoff(np.array([[0.0]]), np.array([[w0]]),
                                  np.array([[500.0]]), np.array([[0.3]]))
            assert abs(d.item()) < 1e-12

    def test_saturated_soil_sheds_everything(self):
        d = sw.surface_runoff(np.array([[15.0]]), np.array([[500.0]]),
                              np.array([[500.0]]), np.array([[0.3]]))
        assert abs(d.item() - 15.0) < 1e-9

    def test_monotone_in_rainfall(self):
        prev = -1.0
        for p in [0.0, 5.0, 10.0, 50.0, 200.0]:
            d = sw.surface_runoff(np.array([[p]]), np.array([[250.0]]),
                                  np.array([[500.0]]), np.array([[0.3]])).item()
            assert d >= prev - 1e-12
            prev = d


# ---------------------------------------------------------------------------
# water balance
# ---------------------------------------------------------------------------


class TestWaterBalance:
    def test_per_hru_residual_is_machine_zero(self, hru_params):
        n_cat = 4
        area = np.full(n_cat, 100e6)
        frac = np.tile(np.array([0.5, 0.3, 0.2]), (n_cat, 1))
        state = sw.SoilState.initialise(n_cat, hru_params, 0.5, area_m2=area)
        rng = np.random.default_rng(1)

        worst = 0.0
        for _ in range(200):
            p = np.where(rng.random(n_cat) < 0.4, rng.gamma(2.0, 12.0, n_cat), 0.0)[:, None]
            f = sw.step(state, p, np.full((n_cat, 1), 4.0), hru_params, frac, area,
                        np.full(n_cat, 12 * 3600.0), np.full(n_cat, 5 * 86400.0),
                        np.full(n_cat, 200 * 86400.0))
            worst = max(worst, float(np.abs(f.residual).max()))
        assert worst < 1e-9, f"water balance residual {worst:.2e} mm"

    def test_basin_scale_closure(self, hru_params):
        """Rain in = ET + reservoir outflow + storage change, to machine precision."""
        n_cat = 3
        area = np.full(n_cat, 200e6)
        frac = np.tile(np.array([0.4, 0.4, 0.2]), (n_cat, 1))
        cell = area[:, None] * frac
        state = sw.SoilState.initialise(n_cat, hru_params, 0.5, area_m2=area)

        w_start = float((state.w * cell).sum()) * MM_TO_M
        res_start = float(state.v_surface.sum() + state.v_subsurface.sum()
                          + state.v_groundwater.sum())

        rng = np.random.default_rng(2)
        rain = out = 0.0
        for _ in range(300):
            p = np.where(rng.random(n_cat) < 0.5, rng.gamma(2.0, 15.0, n_cat), 0.0)[:, None]
            f = sw.step(state, p, np.full((n_cat, 1), 3.5), hru_params, frac, area,
                        np.full(n_cat, 12 * 3600.0), np.full(n_cat, 5 * 86400.0),
                        np.full(n_cat, 200 * 86400.0))
            rain += float((np.broadcast_to(p, cell.shape) * cell).sum()) * MM_TO_M
            out += float(((f.et + f.et_canopy) * cell).sum()) * MM_TO_M
            out += float((f.q_surface + f.q_subsurface + f.q_groundwater).sum()) * 86400.0

        w_end = float((state.w * cell).sum()) * MM_TO_M
        canopy_end = float((state.canopy * cell).sum()) * MM_TO_M
        res_end = float(state.v_surface.sum() + state.v_subsurface.sum()
                        + state.v_groundwater.sum())

        closure = rain - (out + (w_end - w_start) + canopy_end + (res_end - res_start))
        assert abs(closure) / rain < 1e-9, f"closure error {abs(closure) / rain:.2e}"

    def test_storage_stays_within_capacity(self, hru_params):
        n_cat = 2
        area = np.full(n_cat, 50e6)
        frac = np.tile(np.array([0.34, 0.33, 0.33]), (n_cat, 1))
        state = sw.SoilState.initialise(n_cat, hru_params, 0.9, area_m2=area)
        for _ in range(100):
            sw.step(state, np.full((n_cat, 1), 300.0), np.zeros((n_cat, 1)), hru_params,
                    frac, area, np.full(n_cat, 3600.0), np.full(n_cat, 86400.0),
                    np.full(n_cat, 86400.0))
        assert np.all(state.w >= 0.0)
        assert np.all(state.w <= hru_params.wm[None, :] + 1e-9)

    def test_capillary_rise_cannot_exceed_groundwater(self, hru_params):
        """A dry soil over an empty aquifer must not conjure water."""
        n_cat = 1
        area = np.array([50e6])
        frac = np.array([[0.0, 0.0, 1.0]])
        state = sw.SoilState.initialise(n_cat, hru_params, 0.0, area_m2=area)
        state.v_groundwater[:] = 0.0
        f = sw.step(state, np.zeros((1, 1)), np.zeros((1, 1)), hru_params, frac, area,
                    np.array([3600.0]), np.array([86400.0]), np.array([86400.0]))
        assert float(f.dcap.max()) == pytest.approx(0.0, abs=1e-12)
        assert float(state.w.max()) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------


class TestNetwork:
    def test_topological_order_places_parents_first(self, network):
        pos = {int(r): k for k, r in enumerate(network.order)}
        for i in range(network.n):
            d = int(network.downstream[i])
            if d >= 0:
                assert pos[i] < pos[d]

    def test_cycle_is_rejected(self):
        with pytest.raises(ValueError):
            RiverNetwork(
                ids=np.arange(2), downstream=np.array([1, 0]),
                area_m2=np.ones(2) * 1e6, upstream_area_m2=np.ones(2) * 1e6,
                length_m=np.full(2, 1000.0), slope=np.full(2, 0.01),
                bed_elevation_m=np.array([10.0, 5.0]), width_m=np.full(2, 5.0),
                depth_m=np.full(2, 1.0), manning=np.full(2, 0.03),
            )

    def test_cross_section_area_does_not_saturate_at_bankfull(self, network):
        """Regression: a saturating area caps outlet discharge at bankfull and the
        basin never reaches steady state."""
        h_bank = network.depth_m
        a_bank = network.cross_section_area(h_bank)
        a_over = network.cross_section_area(h_bank * 3.0)
        assert np.all(a_over > a_bank * 1.5)

    def test_volume_depth_roundtrip(self, network):
        h = np.linspace(0.1, 12.0, network.n)
        np.testing.assert_allclose(
            network.volume_to_depth(network.depth_to_volume(h)), h, rtol=1e-9
        )

    def test_kirpich_decreases_with_slope(self):
        tc = kirpich_time_of_concentration(np.array([20_000.0, 20_000.0]),
                                           np.array([0.001, 0.05]))
        assert tc[0] > tc[1]

    def test_hydraulic_geometry_monotone_in_area(self):
        w, d = hydraulic_geometry(np.array([100.0, 10_000.0, 250_000.0]))
        assert w[0] < w[1] < w[2]
        assert d[0] < d[1] < d[2]


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------


class TestRouting:
    def test_reaches_steady_state_equal_to_inflow(self, network):
        router = LocalInertialRouter(network, cfl=0.5)
        state = RoutingState.initialise(network)
        lateral = np.array([50.0, 60.0, 0.0, 40.0, 30.0, 0.0, 0.0])

        q_out = 0.0
        for _ in range(150):
            q_out = float(router.advance(state, lateral, 86400.0, 180.0)["q_mean"][6])
        assert q_out == pytest.approx(lateral.sum(), rel=0.05)

    def test_mass_is_conserved(self, network):
        router = LocalInertialRouter(network, cfl=0.5)
        state = RoutingState.initialise(network)
        lateral = np.array([50.0, 60.0, 0.0, 40.0, 30.0, 0.0, 0.0])

        v0 = float(state.volume_m3.sum())
        out_total = 0.0
        n_days = 120
        for _ in range(n_days):
            out_total += float(router.advance(state, lateral, 86400.0, 180.0)["q_mean"][6]) * 86400.0

        v1 = float(state.volume_m3.sum())
        inflow = lateral.sum() * 86400.0 * n_days
        assert abs((inflow - out_total) - (v1 - v0)) / inflow < 1e-6

    def test_no_negative_volumes_under_drying(self, network):
        router = LocalInertialRouter(network, cfl=0.5)
        state = RoutingState.initialise(network, initial_depth_fraction=0.4)
        for _ in range(200):
            router.advance(state, np.zeros(network.n), 86400.0, 180.0)
            assert np.all(state.volume_m3 >= 0.0)
            assert np.all(np.isfinite(state.volume_m3))

    def test_adaptive_dt_respects_courant(self, network):
        router = LocalInertialRouter(network, cfl=0.5)
        deep = np.full(network.n, 30.0)
        dt, n_sub = router.adaptive_dt(deep, dt_target=3600.0)
        assert n_sub >= 1
        assert dt <= 3600.0
        assert dt <= network.max_stable_dt(deep, 0.5) + 1e-6


# ---------------------------------------------------------------------------
# MUSLE
# ---------------------------------------------------------------------------


class TestMusle:
    def test_erodibility_in_physical_range(self):
        k = mu.erodibility_sharpley_williams(
            np.array([70.0, 40.0, 15.0]), np.array([20.0, 35.0, 35.0]),
            np.array([10.0, 25.0, 50.0]), np.array([1.0, 1.5, 2.0]),
        )
        assert np.all((k > 0.0) & (k < 1.0))
        assert k[0] < k[1], "sandiest soil should be least erodible"

    def test_no_runoff_gives_no_yield(self):
        y = mu.musle_yield(
            surface_runoff_mm=np.array([[0.0]]), area_m2=np.array([[50e6]]),
            tconc_s=np.array([[6 * 3600.0]]), k_factor=np.array([[0.03]]),
            c_factor=np.array([[0.1]]), ls2d=np.array([[8.0]]),
            params=mu.MusleParameters(),
        )
        assert y.item() == 0.0

    def test_yield_increases_with_runoff(self):
        kw = dict(area_m2=np.array([[50e6]]), tconc_s=np.array([[6 * 3600.0]]),
                  k_factor=np.array([[0.03]]), c_factor=np.array([[0.1]]),
                  ls2d=np.array([[8.0]]), params=mu.MusleParameters())
        low = mu.musle_yield(surface_runoff_mm=np.array([[5.0]]), **kw).item()
        high = mu.musle_yield(surface_runoff_mm=np.array([[50.0]]), **kw).item()
        assert high > low > 0.0

    def test_yield_magnitude_is_physically_plausible(self):
        """A 20 mm runoff day on 100 km2 of steep cropland should give O(10^2-10^4)
        t/day, not O(10^7). This is the guard against the LS2D sum/mean mix-up."""
        y = mu.musle_yield(
            surface_runoff_mm=np.array([[20.0]]), area_m2=np.array([[100e6]]),
            tconc_s=np.array([[6 * 3600.0]]), k_factor=np.array([[0.03]]),
            c_factor=np.array([[0.05]]), ls2d=np.array([[10.0]]),
            params=mu.MusleParameters(),
        ).item()
        assert 10.0 < y < 1e5, f"implausible yield {y:.3g} t/day"

    def test_class_split_conserves_supplied_fractions(self):
        parts = mu.split_into_classes(np.array([[1000.0]]), np.array([[0.25]]),
                                      np.array([[0.35]]))
        assert parts["clay"].item() == pytest.approx(250.0)
        assert parts["silt"].item() == pytest.approx(350.0)


class TestTriggers:
    def test_strongest_applicable_rule_wins(self):
        ts = mu.TriggerSet.from_config({"triggers": {"enabled": True, "rules": [
            {"p_mm": 80, "ls2d": 100_000, "alpha_mult": 5.0},
            {"p_mm": 80, "ls2d": 300_000, "alpha_mult": 10.0},
        ]}})
        a, _ = ts.multipliers(
            np.array([50.0, 100.0, 100.0, 100.0]),
            np.array([500_000.0, 50_000.0, 150_000.0, 500_000.0]),
        )
        np.testing.assert_allclose(a, [1.0, 1.0, 5.0, 10.0])

    def test_disabled_set_is_a_no_op(self):
        ts = mu.TriggerSet.from_config({"triggers": {"enabled": False, "rules": [
            {"p_mm": 1, "ls2d": 1, "alpha_mult": 99.0}
        ]}})
        a, b = ts.multipliers(np.array([500.0]), np.array([1e9]))
        assert a.item() == 1.0 and b.item() == 1.0

    def test_subbasin_scoped_rule_without_map_raises(self):
        """Silently applying a scoped rule basin-wide would over-erode everywhere."""
        ts = mu.TriggerSet.from_config({"triggers": {"enabled": True, "rules": [
            {"p_mm": 10, "ls2d": 10, "alpha_mult": 5.0, "subbasin": "cauca"}
        ]}})
        with pytest.raises(ValueError, match="subbasin"):
            ts.multipliers(np.array([100.0]), np.array([1000.0]), subbasin=None)


# ---------------------------------------------------------------------------
# sediment
# ---------------------------------------------------------------------------


class TestSediment:
    def test_mass_balance_closes(self, network, sediment_classes):
        router = LocalInertialRouter(network, cfl=0.5)
        r_state = RoutingState.initialise(network)
        s_state = sd.SedimentState.initialise(network.n, sediment_classes)
        s_router = sd.SedimentRouter(network, sediment_classes, 25.0, True)
        lateral = np.array([50.0, 60.0, 0.0, 40.0, 30.0, 0.0, 0.0])

        for _ in range(180):
            v_prev = r_state.volume_m3.copy()
            routed = router.advance(r_state, lateral, 86400.0, 180.0)
            released = sd.deliver_to_channel(
                s_state,
                {"clay": np.array([200.0, 300.0, 0.0, 150.0, 100.0, 0.0, 0.0]),
                 "silt": np.array([300.0, 450.0, 0.0, 225.0, 150.0, 0.0, 0.0])},
                (np.full(7, 0.6), np.full(7, 0.3), np.full(7, 0.1)),
                np.full(7, 12 * 3600.0), np.full(7, 5 * 86400.0),
                np.full(7, 200 * 86400.0), sediment_classes, 86400.0,
            )
            s_router.step(s_state, released, routed["q_mean"], r_state.volume_m3,
                          v_prev, network.flooded_area_m2(routed["depth_mean"]), 86400.0)

        assert sd.mass_balance_error(s_state) < 1e-9

    def test_no_input_means_no_output(self, network, sediment_classes):
        router = LocalInertialRouter(network, cfl=0.5)
        r_state = RoutingState.initialise(network)
        s_state = sd.SedimentState.initialise(network.n, sediment_classes)
        s_router = sd.SedimentRouter(network, sediment_classes, 25.0, True)
        zero = {c.name: np.zeros(network.n) for c in sediment_classes}

        for _ in range(30):
            v_prev = r_state.volume_m3.copy()
            routed = router.advance(r_state, np.full(network.n, 10.0), 86400.0, 180.0)
            released = sd.deliver_to_channel(
                s_state, zero, (np.ones(7), np.zeros(7), np.zeros(7)),
                np.full(7, 3600.0), np.full(7, 86400.0), np.full(7, 86400.0),
                sediment_classes, 86400.0,
            )
            out = s_router.step(s_state, released, routed["q_mean"], r_state.volume_m3,
                                v_prev, network.flooded_area_m2(routed["depth_mean"]),
                                86400.0)
            for res in out.values():
                assert float(res["ssc_mg_l"].max()) == pytest.approx(0.0, abs=1e-12)

    def test_concentration_conversion(self, network, sediment_classes):
        s_router = sd.SedimentRouter(network, sediment_classes)
        # 1 tonne in 1000 m3 = 1 kg/m3 = 1000 mg/L
        c = s_router.concentration_mg_l(np.array([1.0]), np.array([1000.0]))
        assert c.item() == pytest.approx(1000.0, rel=1e-9)

    def test_classes_sorted_finest_first(self, sediment_classes):
        diameters = [c.diameter_mm for c in sediment_classes]
        assert diameters == sorted(diameters)

    def test_silt_settles_faster_than_clay(self, sediment_classes):
        clay, silt = sediment_classes
        assert silt.fall_velocity(25.0) > clay.fall_velocity(25.0)

    def test_scatter_and_cascade_advection_agree_at_steady_state(
        self, network, sediment_classes
    ):
        """The fast (scatter) and reference (cascade) advection paths must converge
        to the same total exported mass once transients have decayed."""
        totals = []
        for cascade in (False, True):
            router = LocalInertialRouter(network, cfl=0.5)
            r_state = RoutingState.initialise(network)
            s_state = sd.SedimentState.initialise(network.n, sediment_classes)
            s_router = sd.SedimentRouter(network, sediment_classes, 25.0,
                                         floodplain_deposition=False, cascade=cascade)
            lateral = np.full(network.n, 20.0)
            yields = {c.name: np.full(network.n, 100.0) for c in sediment_classes}

            for _ in range(400):
                v_prev = r_state.volume_m3.copy()
                routed = router.advance(r_state, lateral, 86400.0, 180.0)
                released = sd.deliver_to_channel(
                    s_state, yields,
                    (np.ones(network.n), np.zeros(network.n), np.zeros(network.n)),
                    np.full(network.n, 3600.0), np.full(network.n, 86400.0),
                    np.full(network.n, 86400.0), sediment_classes, 86400.0,
                )
                s_router.step(s_state, released, routed["q_mean"], r_state.volume_m3,
                              v_prev, network.flooded_area_m2(routed["depth_mean"]),
                              86400.0)
            totals.append(s_state.mass_budget["output"])

        assert totals[0] == pytest.approx(totals[1], rel=0.02)


# ---------------------------------------------------------------------------
# Unit-conversion regressions
#
# Both bugs below produced output that ran without error and looked plausible at
# a glance, which is exactly why they need tests rather than review.
# ---------------------------------------------------------------------------


def test_hydraulic_geometry_rejects_square_metres():
    """Passing m2 for km2 inflated width ~500x and depth ~80x."""
    from mgbsed.model.network import hydraulic_geometry

    w_km2, h_km2 = hydraulic_geometry(np.array([234_407.0]))
    assert 600.0 < w_km2[0] < 1100.0, f"Magdalena at Calamar is ~700-900 m, got {w_km2[0]:.0f}"
    assert 10.0 < h_km2[0] < 25.0, f"expected ~16 m depth, got {h_km2[0]:.1f}"

    with pytest.raises(ValueError, match="SQUARE KILOMETRES"):
        hydraulic_geometry(np.array([234_407.0 * 1e6]))


def test_hargreaves_etp_is_in_mm_per_day():
    """Ra must be converted MJ m-2 day-1 -> mm/day (x0.408) per FAO-56 Eq. 52.

    Without it ETp came out 10.8 mm/day for the Magdalena instead of ~4.4, which
    made P/ETp = 0.50 and implied a water-limited basin.
    """
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "build_forcing", Path(__file__).parent.parent / "scripts" / "05_build_forcing.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dates = pd.date_range("2016-01-01", "2016-12-31", freq="D")
    lat = np.array([5.0])                      # mid-basin
    tmean = np.full((len(dates), 1), 26.0)
    etp = mod.hargreaves_etp(tmean - 4.0, tmean + 4.0, dates, lat)

    mean_etp = float(etp.mean())
    assert 3.0 < mean_etp < 6.0, (
        f"humid-tropical ETp should be ~4-5 mm/day, got {mean_etp:.1f}. "
        "A value near 11 means the Ra unit conversion is missing."
    )
    assert 1100.0 < mean_etp * 365.25 < 2200.0
