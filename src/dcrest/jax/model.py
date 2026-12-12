"""The lumped dCREST forward model in JAX.

Chain, per step and per unit::

    P, T_air --snow--> liquid --interception (ft wm)--> soil column (CREST) + aquifer
    overland --linear reservoir (qc)--> release
    (release + interflow + baseflow + spill) (1 - lf) --Gamma unit hydrograph--> Q

Forcing is ``(T, N)``, parameters are ``(N,)``, discharge is ``(T, N)`` in mm per step. The time
loop is a ``jax.lax.scan``; :func:`simulate` is compiled once per configuration and array shape,
and can be called inside ``jax.jit``, ``jax.grad`` or ``jax.vmap``.
"""
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Mapping, Optional

import jax
import jax.numpy as jnp

from .kernels import (aquifer_step, clamp_min, interception_step, reservoir_step, snow_step,
                      soil_step)
from .params import PARAM_NAMES
from .routing import convolve_uh, gamma_uh, geomorphic_lag_hours

#: The five stores, in the order the model carries them.
STATE_NAMES = ("swe", "canopy", "sm", "gw", "fast")


@dataclass(frozen=True)
class CrestConfig:
    """What a run needs besides parameters and forcing.

    ``dt_hours``   step length; 24 is the configuration of every published result.
    ``uh_nstep``   length of the unit hydrograph in steps.
    ``uh_kmin_h``  lower limit of the unit-hydrograph scale in hours.
    ``bounds``     parameter ranges for calibration and the raw/physical transform; ``None``
                   means :data:`dcrest.jax.BOUNDS`. A released set carries its own, which
                   :func:`dcrest.jax.config_from_meta` puts here.
    """

    dt_hours: float = 24.0
    uh_nstep: int = 30
    uh_kmin_h: float = 1.0
    bounds: Optional[Mapping[str, tuple]] = None

    def __post_init__(self):
        if not 0 < self.dt_hours < float("inf"):
            raise ValueError(f"dt_hours must be positive and finite: {self.dt_hours}")
        if not isinstance(self.uh_nstep, int) or self.uh_nstep < 1:
            raise ValueError(f"uh_nstep must be an integer of at least 1: {self.uh_nstep!r}")
        if not self.uh_kmin_h > 0:
            raise ValueError(f"uh_kmin_h must be positive: {self.uh_kmin_h}")


def initial_states(params, dtype=None):
    """Spin-up seeds: empty snow, canopy and fast stores, soil half full, aquifer at 30 %.

    Returns a dict keyed by :data:`STATE_NAMES`. Discard a warm-up period instead of tuning these.
    """
    wm = params["wm"]
    z = jnp.zeros(jnp.shape(wm), jnp.result_type(wm) if dtype is None else dtype)
    return {"swe": z, "canopy": z, "sm": 0.5 * wm, "gw": 0.3 * params["hmaxaq"], "fast": z}


def default_unroll():
    """Scan steps fused per loop iteration: 8 on an accelerator, 1 on the CPU."""
    return 1 if jax.default_backend() == "cpu" else 8


def _make_step(p, capacity, dt_hours, fluxes):
    def step(carry, x):
        swe, wt, sm, gw, qs = carry
        P_t, TA_t, PET_t = x
        if fluxes:
            stored = swe + wt + sm + gw + qs
        liquid, swe = snow_step(swe, P_t, TA_t, p["tsnow"], p["ddf"], dt_hours)
        liquid, pet_soil, wt, et_canopy = interception_step(wt, liquid, PET_t, p["ke"], capacity)
        soil = soil_step(sm, gw, liquid, pet_soil, p["wm"], p["b"], p["im"], p["ke"], p["fc"],
                         p["hmaxaq"], dt_hours, return_et=fluxes)
        over, inter, sm, aquifer_et = soil[:4]
        base, spill, sm, gw = aquifer_step(gw, sm, aquifer_et, p["ksoil"], p["hmaxaq"], p["gwc"],
                                           p["gwe"], dt_hours)
        # non-finite fluxes are zeroed and stores kept non-negative, so one pathological unit
        # cannot poison the gradient of the batch
        fast = jnp.nan_to_num(over)
        slow = jnp.nan_to_num(inter + (base + spill))
        release, qs = reservoir_step(qs, fast, p["qc"], dt_hours)
        q = (release + slow) * (1.0 - p["lf"])
        sm = clamp_min(jnp.nan_to_num(sm), 0.0)
        gw = clamp_min(jnp.nan_to_num(gw), 0.0)
        wt = clamp_min(jnp.nan_to_num(wt), 0.0)
        if fluxes:
            storage = swe + wt + sm + gw + qs
            return (swe, wt, sm, gw, qs), (q, {
                "precip": P_t, "et_canopy": et_canopy, "et_soil": soil[4], "runoff": q,
                "loss": (release + slow) - q, "storage": storage,
                "storage_change": storage - stored})
        return (swe, wt, sm, gw, qs), q

    return step


def _run(p, area_km2, P, TA, PET, *, dt_hours, uh_nstep, uh_kmin_h, fluxes, remat, unroll):
    st = initial_states(p, P.dtype)
    carry = tuple(st[k] for k in STATE_NAMES)
    step = _make_step(p, p["ft"] * p["wm"], dt_hours, fluxes)
    if remat:
        step = jax.checkpoint(step)
    _, out = jax.lax.scan(step, carry, (P, TA, PET), unroll=unroll)
    runoff, flux = out if fluxes else (out, None)
    lag = geomorphic_lag_hours(area_km2)
    w = gamma_uh(p["nshape"], lag * p["kmult"], uh_nstep, dt_hours, uh_kmin_h)
    q = convolve_uh(runoff, w)
    return (q, flux) if fluxes else q


@lru_cache(maxsize=None)
def _compiled(dt_hours, uh_nstep, uh_kmin_h, fluxes, remat, unroll):
    # inline=True: inside an enclosing jit/grad the model is traced into the caller's graph
    return jax.jit(partial(_run, dt_hours=dt_hours, uh_nstep=uh_nstep, uh_kmin_h=uh_kmin_h,
                           fluxes=fluxes, remat=remat, unroll=unroll), inline=True)


def simulate(precip, tair, pet, params, config=None, *, return_fluxes=False, remat=False,
             unroll=None):
    """Run the model.

    Parameters
    ----------
    precip, tair, pet
        ``(T, N)`` arrays: precipitation [mm/step], air temperature [degC], potential
        evaporation [mm/step]. Finite everywhere; fill gaps before simulating.
    params
        Dict of the sixteen parameters as ``(N,)`` arrays, plus ``area_km2``.
    config
        A :class:`CrestConfig`; ``None`` is the daily default. For a stored set use
        :func:`dcrest.jax.config_from_meta`.
    return_fluxes
        Also return a dict of ``(T, N)`` arrays that closes the water balance of every step:
        ``precip = et_canopy + et_soil + runoff + loss + storage_change``. ``et_canopy`` is the
        evaporation from the interception store, ``et_soil`` that from the input, the soil and
        the aquifer, ``runoff`` the water entering the unit hydrograph, ``loss`` the fraction
        ``lf`` removed before it, ``storage`` the five stores summed at the end of the step.
    remat
        Recompute each step in the backward pass instead of storing its intermediates
        (``jax.checkpoint``); use it when differentiating long series of many units.
    unroll
        Steps fused per iteration of the scan; ``None`` picks 8 on a GPU and 1 on the CPU.

    Returns
    -------
    Discharge ``(T, N)`` in mm per step, or ``(discharge, fluxes)`` with ``return_fluxes``.
    """
    cfg = CrestConfig() if config is None else config
    precip, tair, pet = jnp.asarray(precip), jnp.asarray(tair), jnp.asarray(pet)
    if precip.ndim != 2 or tair.shape != precip.shape or pet.shape != precip.shape:
        raise ValueError("precip, tair and pet must share one (T, N) shape; got "
                         f"{precip.shape}, {tair.shape}, {pet.shape}")
    missing = [k for k in PARAM_NAMES + ("area_km2",) if k not in params]
    if missing:
        raise KeyError(f"missing parameters: {missing}")
    dtype = precip.dtype
    p = {k: jnp.asarray(params[k], dtype) for k in PARAM_NAMES}
    area = jnp.asarray(params["area_km2"], dtype)
    bad = [k for k in PARAM_NAMES if p[k].shape != (precip.shape[1],)]
    if bad or area.shape != (precip.shape[1],):
        raise ValueError(f"every parameter must have shape ({precip.shape[1]},) to match the "
                         f"forcing; check {bad or ['area_km2']}")
    fn = _compiled(float(cfg.dt_hours), int(cfg.uh_nstep), float(cfg.uh_kmin_h),
                   bool(return_fluxes), bool(remat),
                   default_unroll() if unroll is None else int(unroll))
    return fn(p, area, precip, tair.astype(dtype), pet.astype(dtype))


__all__ = ["CrestConfig", "STATE_NAMES", "initial_states", "simulate", "default_unroll"]
