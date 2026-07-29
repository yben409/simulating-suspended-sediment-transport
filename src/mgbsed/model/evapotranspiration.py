"""Penman-Monteith potential evapotranspiration, as used by MGB-IPH.

MGB-IPH computes ETp per Hydrological Response Unit, because albedo, LAI,
roughness length and canopy resistance all differ by land cover. This module
implements the combination equation in the form given by Collischonn et al.
(2007) and Pontes et al. (2017).

All functions are pure and fully vectorised over numpy arrays; every array
argument must broadcast against the others.

Units
-----
temperature       degC
pressure          kPa
radiation         MJ m-2 day-1
wind              m s-1
resistances       s m-1
returned ETp      mm day-1
"""

from __future__ import annotations

import numpy as np

# --- physical constants ----------------------------------------------------
VON_KARMAN = 0.41
CP_AIR = 1.013e-3          # specific heat of moist air [MJ kg-1 degC-1]
EPS_RATIO = 0.622          # ratio molecular weight water vapour / dry air
R_DRY_AIR = 0.287          # specific gas constant [kJ kg-1 K-1]
STEFAN_BOLTZMANN = 4.903e-9  # [MJ K-4 m-2 day-1]
SECONDS_PER_DAY = 86400.0


def latent_heat_vaporisation(t_air: np.ndarray) -> np.ndarray:
    """Latent heat of vaporisation [MJ kg-1] (Harrison, 1963)."""
    return 2.501 - 2.361e-3 * np.asarray(t_air, dtype=float)


def saturation_vapour_pressure(t: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure [kPa] (Tetens)."""
    t = np.asarray(t, dtype=float)
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def svp_slope(t_air: np.ndarray) -> np.ndarray:
    """Slope of the saturation vapour pressure curve, Delta [kPa degC-1]."""
    t = np.asarray(t_air, dtype=float)
    return 4098.0 * saturation_vapour_pressure(t) / (t + 237.3) ** 2


def psychrometric_constant(pressure_kpa: np.ndarray, t_air: np.ndarray) -> np.ndarray:
    """gamma [kPa degC-1]."""
    lam = latent_heat_vaporisation(t_air)
    return CP_AIR * np.asarray(pressure_kpa, dtype=float) / (EPS_RATIO * lam)


def air_density(pressure_kpa: np.ndarray, t_air: np.ndarray) -> np.ndarray:
    """Moist-air density [kg m-3] from the ideal gas law."""
    t_kelvin = np.asarray(t_air, dtype=float) + 273.15
    return np.asarray(pressure_kpa, dtype=float) / (R_DRY_AIR * t_kelvin)


def vapour_pressure_from_dewpoint(t_dew: np.ndarray) -> np.ndarray:
    """Actual vapour pressure e_a [kPa]."""
    return saturation_vapour_pressure(t_dew)


def vapour_pressure_from_rh(t_air: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Actual vapour pressure e_a [kPa] from relative humidity in percent."""
    return saturation_vapour_pressure(t_air) * np.clip(np.asarray(rh_pct, float), 0, 100) / 100.0


def aerodynamic_resistance(
    wind_speed: np.ndarray,
    z0: np.ndarray,
    measurement_height_m: float = 10.0,
    min_wind: float = 0.5,
) -> np.ndarray:
    """Aerodynamic resistance r_a [s m-1].

    MGB-IPH uses the neutral-stability logarithmic profile with a single
    roughness length per HRU:

        r_a = ln(z_m / z_0)^2 / (k^2 * u_z)

    Zero-plane displacement is folded into ``z0`` (the calibrated values in
    ``hru_params_*.yaml`` are effective roughness lengths). Wind is floored so
    that calm days do not produce an infinite resistance.
    """
    u = np.maximum(np.asarray(wind_speed, dtype=float), min_wind)
    z0 = np.clip(np.asarray(z0, dtype=float), 1e-4, measurement_height_m / 3.0)
    return np.log(measurement_height_m / z0) ** 2 / (VON_KARMAN**2 * u)


def net_radiation(
    solar_radiation: np.ndarray,
    albedo: np.ndarray,
    t_air: np.ndarray,
    vapour_pressure: np.ndarray,
    clear_sky_radiation: np.ndarray | None = None,
) -> np.ndarray:
    """Net radiation R_n [MJ m-2 day-1] following FAO-56.

    ``clear_sky_radiation`` (R_so) drives the cloudiness correction on the
    outgoing longwave term. If not supplied it is approximated as
    ``0.75 * solar_radiation`` scaled up, i.e. the sky is assumed to be
    moderately cloudy -- adequate for a daily large-basin model but the main
    reason to pass R_so explicitly when it is available.
    """
    rs = np.asarray(solar_radiation, dtype=float)
    alb = np.asarray(albedo, dtype=float)
    t_k = np.asarray(t_air, dtype=float) + 273.15
    ea = np.asarray(vapour_pressure, dtype=float)

    rns = (1.0 - alb) * rs

    if clear_sky_radiation is None:
        rso = np.maximum(rs / 0.75, 1e-6)
    else:
        rso = np.maximum(np.asarray(clear_sky_radiation, dtype=float), 1e-6)

    cloud_factor = np.clip(1.35 * np.clip(rs / rso, 0.0, 1.0) - 0.35, 0.05, 1.0)
    rnl = (
        STEFAN_BOLTZMANN
        * t_k**4
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0)))
        * cloud_factor
    )
    return rns - rnl


def penman_monteith(
    t_air: np.ndarray,
    vapour_pressure: np.ndarray,
    pressure_kpa: np.ndarray,
    wind_speed: np.ndarray,
    solar_radiation: np.ndarray,
    albedo: np.ndarray,
    z0: np.ndarray,
    surface_resistance: np.ndarray,
    clear_sky_radiation: np.ndarray | None = None,
    soil_heat_flux: np.ndarray | float = 0.0,
    measurement_height_m: float = 10.0,
) -> np.ndarray:
    """Potential evapotranspiration [mm day-1].

        ETp = 1/lambda * ( Delta*(Rn - G) + rho_a*cp*(es - ea)/ra )
                        / ( Delta + gamma*(1 + rs/ra) )

    Open water and bare-water HRUs are handled naturally by passing
    ``surface_resistance = 0``, which collapses the expression to the Penman
    open-water evaporation.
    """
    t_air = np.asarray(t_air, dtype=float)
    ea = np.asarray(vapour_pressure, dtype=float)

    delta = svp_slope(t_air)
    gamma = psychrometric_constant(pressure_kpa, t_air)
    lam = latent_heat_vaporisation(t_air)
    rho = air_density(pressure_kpa, t_air)

    es = saturation_vapour_pressure(t_air)
    vpd = np.maximum(es - ea, 0.0)

    ra = aerodynamic_resistance(wind_speed, z0, measurement_height_m)
    rs = np.maximum(np.asarray(surface_resistance, dtype=float), 0.0)

    rn = net_radiation(solar_radiation, albedo, t_air, ea, clear_sky_radiation)
    available_energy = rn - np.asarray(soil_heat_flux, dtype=float)

    # rho*cp*VPD/ra is in MJ m-2 s-1 -> multiply by seconds per day
    aerodynamic_term = rho * CP_AIR * vpd / ra * SECONDS_PER_DAY

    numerator = delta * available_energy + aerodynamic_term
    denominator = delta + gamma * (1.0 + rs / ra)

    etp = numerator / (lam * denominator)
    # Negative ETp (strong net longwave loss on cold, humid nights) is physically
    # condensation; MGB-IPH clips it rather than adding dew to the soil store.
    return np.maximum(etp, 0.0)


def hargreaves_etp(
    t_mean: np.ndarray,
    t_min: np.ndarray,
    t_max: np.ndarray,
    extraterrestrial_radiation: np.ndarray,
) -> np.ndarray:
    """Fallback ETp [mm day-1] when wind/humidity/radiation are unavailable.

    Useful for IDEAM stations that report temperature only. Keep it as a
    fallback, not a default: it has no canopy term, so it cannot distinguish
    HRUs and will flatten the land-cover signal the sediment model relies on.
    """
    ra = np.asarray(extraterrestrial_radiation, dtype=float)
    tr = np.maximum(np.asarray(t_max, float) - np.asarray(t_min, float), 0.0)
    return np.maximum(0.0023 * ra * (np.asarray(t_mean, float) + 17.8) * np.sqrt(tr) / 2.45, 0.0)


def extraterrestrial_radiation(day_of_year: np.ndarray, latitude_deg: np.ndarray) -> np.ndarray:
    """R_a [MJ m-2 day-1] (FAO-56 eq. 21). Needed by :func:`hargreaves_etp`."""
    doy = np.asarray(day_of_year, dtype=float)
    phi = np.deg2rad(np.asarray(latitude_deg, dtype=float))

    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    # Clip guards the polar day/night domain error; irrelevant at Magdalena
    # latitudes but keeps the function safe for reuse.
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0))

    return (
        24.0 * 60.0 / np.pi * 0.0820 * dr
        * (ws * np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.sin(ws))
    )
