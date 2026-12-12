"""Gamma unit hydrograph and causal convolution (``docs/model.md``, Sect. 4)."""
import jax.numpy as jnp
from jax.scipy.special import gammaln

from .kernels import clamp_min


def geomorphic_lag_hours(area_km2, coeff=0.35, exponent=0.38):
    """Prior response lag in hours from the drainage area: ``coeff (A / 1000)^exponent`` days.

    Areas below 1 km2 are treated as 1 km2. ``kmult`` multiplies this lag to give the scale of
    the unit hydrograph, which keeps the parameter comparable across catchment sizes.
    """
    return coeff * jnp.power(clamp_min(area_km2, 1.0) / 1000.0, exponent) * 24.0


def gamma_uh(nshape, kscale_h, nstep=30, dt_hours=24.0, kmin_h=1.0, eps=1e-6):
    """Discrete Gamma unit hydrograph, shape ``(nstep, N)``; every column sums to one.

    ``w_i ~ (t_i / k)^(n-1) exp(-t_i / k) / Gamma(n)`` at the step midpoints ``t_i``, normalised,
    with ``n`` held in [0.5, 12] and ``k = max(kscale_h, kmin_h)``.
    """
    n = jnp.clip(nshape, 0.5, 12.0)
    n = jnp.where((nshape >= 0.5) & (nshape <= 12.0), nshape, n)     # torch.clamp subgradient
    k = clamp_min(kscale_h, kmin_h)
    t = (jnp.arange(nstep, dtype=n.dtype) + 0.5) * dt_hours
    tt = t[:, None] / k[None, :]
    logw = (n[None, :] - 1.0) * jnp.log(tt + eps) - tt - gammaln(n[None, :])
    w = jnp.exp(logw)
    return w / clamp_min(w.sum(0, keepdims=True), eps)


def convolve_uh(runoff, weights):
    """``out[t] = sum_l weights[l] * runoff[t - l]`` per unit, the series starting from rest.

    ``runoff`` is ``(T, N)``, ``weights`` is ``(L, N)``. The first ``L`` steps are ramp-up and
    belong inside the warm-up period.
    """
    T, L = runoff.shape[0], weights.shape[0]
    out = jnp.zeros_like(runoff)
    for lag in range(min(L, T)):
        out = out + jnp.pad(runoff[: T - lag] * weights[lag][None, :], ((lag, 0), (0, 0)))
    return out


__all__ = ["geomorphic_lag_hours", "gamma_uh", "convolve_uh"]
