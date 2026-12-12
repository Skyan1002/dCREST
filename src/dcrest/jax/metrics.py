"""Skill metrics: differentiable ``nse`` and ``kge`` (JAX) and a NumPy ``summary`` for reporting.

All reduce over time and return one value per unit. Days enter where the observation and the
simulation are finite and ``mask`` (``(T,)`` or ``(T, N)``, optional) is true.
"""
import jax.numpy as jnp
import numpy as np

from .kernels import clamp_min


def _mask(sim, obs, mask):
    m = jnp.isfinite(obs) & jnp.isfinite(sim)
    if mask is None:
        return m
    return m & (mask[:, None] if mask.ndim == 1 else mask)


def nse(sim, obs, mask=None, eps=1e-8):
    """Nash-Sutcliffe efficiency per unit, ``1 - MSE / (var(obs) + eps)``."""
    m = _mask(sim, obs, mask)
    n = clamp_min(m.sum(0), 1)
    om = jnp.where(m, obs, 0.0).sum(0) / n
    oc = jnp.where(m, obs - om[None, :], 0.0)
    resid = jnp.where(m, sim - obs, 0.0)
    return 1.0 - ((resid ** 2).sum(0) / n) / ((oc ** 2).sum(0) / n + eps)


def kge(sim, obs, mask=None, eps=1e-8, components=False):
    """Kling-Gupta efficiency (Gupta et al., 2009) per unit.

    With ``components=True`` returns ``(kge, (r, alpha, beta))``. Same definition, including the
    ``eps`` terms, as ``dcrest.metrics.kge`` of the PyTorch API.
    """
    m = _mask(sim, obs, mask)
    n = clamp_min(m.sum(0), 1)
    sm = jnp.where(m, sim, 0.0).sum(0) / n
    om = jnp.where(m, obs, 0.0).sum(0) / n
    sc = jnp.where(m, sim - sm[None, :], 0.0)
    oc = jnp.where(m, obs - om[None, :], 0.0)
    ss = jnp.sqrt((sc ** 2).sum(0) / n + eps)
    so = jnp.sqrt((oc ** 2).sum(0) / n + eps)
    r = ((sc * oc).sum(0) / n) / (ss * so + eps)
    alpha = ss / (so + eps)
    beta = sm / (om + eps)
    value = 1.0 - jnp.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2 + eps)
    return (value, (r, alpha, beta)) if components else value


def summary(sim, obs, mask=None, min_obs=730):
    """Per-unit NumPy metrics in double precision: ``nse, kge, r, alpha, beta, n``.

    No ``eps`` and no variance floor: these are the numbers to report. Units with fewer than
    ``min_obs`` usable days get NaN.
    """
    q, obs = np.asarray(sim, np.float64), np.asarray(obs, np.float64)
    m = np.isfinite(obs) & np.isfinite(q)
    if mask is not None:
        mask = np.asarray(mask, bool)
        m &= mask[:, None] if mask.ndim == 1 else mask
    n = m.sum(0)
    nn = np.maximum(n, 1)
    om = np.where(m, obs, 0).sum(0) / nn
    sm = np.where(m, q, 0).sum(0) / nn
    oc = np.where(m, obs - om, 0)
    sc = np.where(m, q - sm, 0)
    so = np.sqrt((oc ** 2).sum(0) / nn)
    ss = np.sqrt((sc ** 2).sum(0) / nn)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (sc * oc).sum(0) / nn / (ss * so)
        nse_v = 1 - (np.where(m, q - obs, 0) ** 2).sum(0) / (oc ** 2).sum(0)
        alpha = ss / so
        beta = sm / om
        kge_v = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    out = {"nse": nse_v, "kge": kge_v, "r": r, "alpha": alpha, "beta": beta}
    for a in out.values():
        a[n < min_obs] = np.nan
    out["n"] = n
    return out


__all__ = ["nse", "kge", "summary"]
