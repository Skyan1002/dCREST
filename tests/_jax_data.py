"""Synthetic forcing and parameters for the dcrest.jax tests (NumPy only)."""
import numpy as np


def forcing(T=800, N=5, seed=11, dtype=np.float64, tmean=6.0):
    """Seasonal forcing with storms, dry spells and, at the default ``tmean``, snow."""
    rng = np.random.default_rng(seed)
    season = np.sin(2 * np.pi * np.arange(T) / 365.25)[:, None]
    P = np.where(rng.random((T, N)) < 0.35, rng.gamma(0.8, 9.0, (T, N)), 0.0)
    TA = tmean + 12 * season + rng.normal(0, 2.5, (T, N))
    PET = np.clip(2.5 + 2.0 * season + 0.2 * rng.normal(size=(T, N)), 0.1, None)
    area = np.geomspace(35.0, 40000.0, N)
    return P.astype(dtype), TA.astype(dtype), PET.astype(dtype), area.astype(dtype)


def random_parameters(bounds, N, area, seed=5, dtype=np.float64, spread=(0.1, 0.9)):
    """One parameter set per unit, uniform in the inner part of the box.

    The interception fraction is kept small (capacity of a few tens of mm): a store of half the
    soil capacity would swallow every storm and leave the soil kernel untested.
    """
    rng = np.random.default_rng(seed)
    p = {k: lo + (hi - lo) * rng.uniform(*spread, N) for k, (lo, hi) in bounds.items()}
    p["ft"] = rng.uniform(0.005, 0.03, N)
    p["area_km2"] = np.asarray(area)
    return {k: v.astype(dtype) for k, v in p.items()}
