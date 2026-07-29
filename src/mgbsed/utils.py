"""Small numerical helpers shared across the model."""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager

import numpy as np


def batch_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation, fully vectorised.

    ``np.interp`` only accepts a single 1-D table, so interpolating a different
    curve for every reach would need a Python loop over reaches -- unacceptable
    inside a solver that takes hundreds of thousands of steps. This does all
    rows at once.

    Parameters
    ----------
    x
        ``(n,)`` query points, one per row.
    xp
        ``(n, L)`` breakpoints, each row strictly increasing.
    fp
        ``(n, L)`` values at the breakpoints.

    Returns
    -------
    ``(n,)`` interpolated values, clamped at the table ends.
    """
    x = np.asarray(x, dtype=float)
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)

    if xp.shape != fp.shape:
        raise ValueError(f"xp {xp.shape} and fp {fp.shape} must have the same shape")
    if x.shape[0] != xp.shape[0]:
        raise ValueError(f"x has {x.shape[0]} rows but the table has {xp.shape[0]}")

    n_levels = xp.shape[1]
    if n_levels < 2:
        return fp[:, 0]

    # Number of breakpoints strictly below x -> upper bracket index.
    hi = np.clip((x[:, None] > xp).sum(axis=1), 1, n_levels - 1)
    lo = hi - 1

    rows = np.arange(x.shape[0])
    x_lo, x_hi = xp[rows, lo], xp[rows, hi]
    f_lo, f_hi = fp[rows, lo], fp[rows, hi]

    span = x_hi - x_lo
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(span > 0, (x - x_lo) / span, 0.0)
    w = np.clip(w, 0.0, 1.0)

    out = f_lo + w * (f_hi - f_lo)
    # Clamp outside the table rather than extrapolating: extrapolating a
    # level-volume curve produces negative depths on the first dry step.
    out = np.where(x <= xp[:, 0], fp[:, 0], out)
    out = np.where(x >= xp[:, -1], fp[:, -1], out)
    return out


def scatter_add(target: np.ndarray, index: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``target[index] += values`` with correct handling of repeated indices.

    Plain fancy-index assignment silently keeps only the last write when an
    index repeats, which in a river network means losing every tributary but
    one at a confluence.
    """
    np.add.at(target, index, values)
    return target


def kling_gupta_components(
    obs: np.ndarray, sim: np.ndarray
) -> tuple[float, float, float, float]:
    """Return ``(kge, r, alpha, beta)``; NaNs in either series are dropped."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    if mask.sum() < 3:
        return (np.nan,) * 4

    o, s = obs[mask], sim[mask]
    mu_o, mu_s = o.mean(), s.mean()
    sd_o, sd_s = o.std(ddof=0), s.std(ddof=0)

    if sd_o == 0 or sd_s == 0 or mu_o == 0:
        return (np.nan,) * 4

    r = float(np.corrcoef(o, s)[0, 1])
    alpha = float(sd_s / sd_o)
    beta = float(mu_s / mu_o)
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return kge, r, alpha, beta


def stokes_fall_velocity(
    diameter_m: float | np.ndarray,
    particle_density: float = 2650.0,
    water_density: float = 1000.0,
    water_temperature_c: float = 20.0,
) -> np.ndarray:
    """Terminal settling velocity [m/s] from Stokes' law.

        w_s = g * (rho_s - rho_w) * d^2 / (18 * mu)

    Valid for the clay (0.001 mm) and silt (0.016 mm) classes the model routes,
    where the particle Reynolds number stays well below 1. It would *not* be
    valid for sand, which is why sand is excluded from suspended transport here
    (as in the paper).

    Dynamic viscosity follows an empirical fit for water between 0 and 40 degC.
    """
    d = np.asarray(diameter_m, dtype=float)
    t = float(water_temperature_c)
    # Vogel-type fit, mu in Pa.s
    mu = 1.0e-3 * (1.0 + 0.0337 * (20.0 - t) + 0.000221 * (20.0 - t) ** 2) ** 1.0
    mu = max(mu, 2.0e-4)
    ws = 9.81 * (particle_density - water_density) * d**2 / (18.0 * mu)
    return ws


def setup_logging(level: str = "INFO", stream=sys.stderr) -> logging.Logger:
    """Configure the package logger once and return it."""
    logger = logging.getLogger("mgbsed")
    if not logger.handlers:
        handler = logging.StreamHandler(stream)
        handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger


@contextmanager
def timed(label: str, logger: logging.Logger | None = None):
    """Log the wall time of a block -- the routing loop is the slow part."""
    log = logger or logging.getLogger("mgbsed")
    t0 = time.perf_counter()
    try:
        yield
    finally:
        log.info("%s took %.1f s", label, time.perf_counter() - t0)
