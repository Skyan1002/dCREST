"""Two checks a differentiable model makes cheap: dead parameters and the water balance."""
import jax
import jax.numpy as jnp
import numpy as np

from .calibrate import nse_loss
from .model import CrestConfig, _run, simulate
from .params import PARAM_NAMES


def zero_gradient_flags(precip, tair, pet, obs, params, config=None, mask=None):
    """Where the loss of a unit does not respond to a parameter at all.

    Differentiates each unit's :func:`dcrest.jax.nse_loss` with respect to each physical
    parameter at ``params`` and returns the boolean array ``(N, 16)`` (columns in
    :data:`dcrest.jax.PARAM_NAMES` order) of derivatives that are exactly zero. An exact zero
    means a ``min``, ``max`` or threshold upstream never switches over the record (no snow for
    ``tsnow`` and ``ddf``, an interflow limit that never binds for ``fc``): the data say nothing
    about that parameter there, which a derivative-free optimiser cannot report. Run it in double
    precision (``jax.config.update("jax_enable_x64", True)``) for published numbers.
    """
    cfg = CrestConfig() if config is None else config
    P = jnp.asarray(precip)
    dtype = P.dtype
    TA, PET, OBS, area = (jnp.asarray(a, dtype) for a in (tair, pet, obs, params["area_km2"]))
    msk = None if mask is None else jnp.asarray(mask, bool)
    kw = dict(dt_hours=float(cfg.dt_hours), uh_nstep=int(cfg.uh_nstep),
              uh_kmin_h=float(cfg.uh_kmin_h), fluxes=False, remat=True, unroll=1)

    def total(theta, area, P, TA, PET, OBS, msk):
        q = _run(dict(zip(PARAM_NAMES, theta)), area, P, TA, PET, **kw)
        return nse_loss(q, OBS, msk)[0].sum()          # units are independent: one pass, all rows

    theta = [jnp.asarray(params[k], dtype) for k in PARAM_NAMES]
    grad = jax.jit(jax.grad(total))(theta, area, P, TA, PET, OBS, msk)
    return np.stack([np.asarray(g) for g in grad], 1) == 0


def water_balance(precip, tair, pet, params, config=None):
    """Relative water-balance residual of every unit over the whole run.

    ``(sum P - sum(et_canopy + et_soil + runoff + loss) - storage change) / sum P`` from the
    recorded fluxes of :func:`dcrest.jax.simulate`; rounding error only (about 1e-15 in double
    precision, 1e-6 in single).
    """
    _, f = simulate(precip, tair, pet, params, config, return_fluxes=True)
    out = f["et_canopy"] + f["et_soil"] + f["runoff"] + f["loss"] + f["storage_change"]
    total = np.asarray(f["precip"].sum(0))
    return np.asarray((f["precip"] - out).sum(0)) / np.where(total > 0, total, 1.0)


__all__ = ["zero_gradient_flags", "water_balance"]
