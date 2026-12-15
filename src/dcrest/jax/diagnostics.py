"""Two checks a differentiable model makes cheap: dead parameters and the water balance."""
import jax
import jax.numpy as jnp
import numpy as np

from .calibrate import nse_loss
from .model import CrestConfig, _run, simulate, snow_inputs
from .params import parameter_names


def zero_gradient_flags(precip, tair, pet, obs, params, config=None, mask=None, *, doy=None):
    """Where the loss of a unit does not respond to a parameter at all.

    Differentiates each unit's :func:`dcrest.jax.nse_loss` with respect to each physical
    parameter at ``params`` and returns the boolean array ``(N, P)`` (columns in
    :func:`dcrest.jax.parameter_names` order) of derivatives that are exactly zero. An exact zero
    means a ``min``, ``max`` or threshold upstream never switches over the record (no snow for
    ``tsnow`` and ``ddf``, an interflow limit that never binds for ``fc``): the data say nothing
    about that parameter there, which a derivative-free optimiser cannot report. Run it in double
    precision (``jax.config.update("jax_enable_x64", True)``) for published numbers.
    """
    cfg = CrestConfig() if config is None else config
    names = parameter_names(cfg)
    P = jnp.asarray(precip)
    dtype = P.dtype
    TA, PET, OBS, area = (jnp.asarray(a, dtype) for a in (tair, pet, obs, params["area_km2"]))
    msk = None if mask is None else jnp.asarray(mask, bool)
    aux = (snow_inputs(doy, params.get("elev_m"), P.shape[0], dtype)
           if cfg.snow == "snow17" else {})
    kw = dict(dt_hours=float(cfg.dt_hours), uh_nstep=int(cfg.uh_nstep),
              uh_kmin_h=float(cfg.uh_kmin_h), fluxes=False, remat=True, unroll=1, snow=cfg.snow)

    def total(theta, area, P, TA, PET, OBS, msk, aux):
        q = _run(dict(zip(names, theta)), area, P, TA, PET, aux, **kw)
        return nse_loss(q, OBS, msk)[0].sum()          # units are independent: one pass, all rows

    theta = [jnp.asarray(params[k], dtype) for k in names]
    grad = jax.jit(jax.grad(total))(theta, area, P, TA, PET, OBS, msk, aux)
    return np.stack([np.asarray(g) for g in grad], 1) == 0


def water_balance(precip, tair, pet, params, config=None, *, doy=None):
    """Relative water-balance residual of every unit over the whole run.

    ``(sum(P + snow correction) - sum(et_canopy + et_soil + runoff + loss) - storage change) /
    sum P`` from the recorded fluxes of :func:`dcrest.jax.simulate` (the snow correction, the
    water added by Snow-17's ``scf``, is zero in the degree-day configuration); rounding error
    only (about 1e-15 in double precision, 1e-6 in single).
    """
    _, f = simulate(precip, tair, pet, params, config, doy=doy, return_fluxes=True)
    inp = f["precip"] + f["snow_correction"] if "snow_correction" in f else f["precip"]
    out = f["et_canopy"] + f["et_soil"] + f["runoff"] + f["loss"] + f["storage_change"]
    total = np.asarray(f["precip"].sum(0))
    return np.asarray((inp - out).sum(0)) / np.where(total > 0, total, 1.0)


__all__ = ["zero_gradient_flags", "water_balance"]
