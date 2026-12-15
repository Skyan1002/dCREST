"""The lumped dCREST forward model in JAX.

Chain, per step and per unit::

    P, T_air --snow--> liquid --interception (ft wm)--> soil column (CREST) + aquifer
    overland --linear reservoir (qc)--> release
    (release + interflow + baseflow + spill) (1 - lf) --Gamma unit hydrograph--> Q

Forcing is ``(T, N)``, parameters are ``(N,)``, discharge is ``(T, N)`` in mm per step. The time
loop is a ``jax.lax.scan``; :func:`simulate` is compiled once per configuration and array shape,
and can be called inside ``jax.jit``, ``jax.grad`` or ``jax.vmap``. The snow module is the
degree-day scheme of the paper by default; ``CrestConfig(snow="snow17")`` selects Snow-17, the
snow model EF5 couples with CREST.
"""
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Mapping, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .kernels import (aquifer_step, atmospheric_pressure_mb, clamp_min, interception_step,
                      reservoir_step, seasonal_melt_weight, snow17_step, snow_step, soil_step)
from .params import parameter_names
from .routing import convolve_uh, gamma_uh, geomorphic_lag_hours

#: The five stores of the degree-day configuration, in the order the model carries them.
STATE_NAMES = ("swe", "canopy", "sm", "gw", "fast")
#: The states of the Snow-17 configuration: ice and liquid water of the pack, antecedent
#: temperature index, heat deficit, then the four stores below the snow.
SNOW17_STATE_NAMES = ("wi", "wq", "ati", "deficit", "canopy", "sm", "gw", "fast")
SNOW_SCHEMES = ("degree_day", "snow17")


@dataclass(frozen=True)
class CrestConfig:
    """What a run needs besides parameters and forcing.

    ``dt_hours``   step length; 24 is the configuration of every published result.
    ``uh_nstep``   length of the unit hydrograph in steps.
    ``uh_kmin_h``  lower limit of the unit-hydrograph scale in hours.
    ``bounds``     parameter ranges for calibration and the raw/physical transform; ``None``
                   means the ranges of the snow scheme (:func:`dcrest.jax.resolve_bounds`). A
                   released set carries its own, which :func:`dcrest.jax.config_from_meta` puts
                   here.
    ``snow``       ``"degree_day"`` (two parameters, ``tsnow`` and ``ddf``) or ``"snow17"``
                   (Snow-17 with ``scf``, ``mfmax``, ``mfmin``, ``uadj`` and ``pxtemp``; the
                   simulation then needs the day of the year and each unit's ``elev_m``).
    """

    dt_hours: float = 24.0
    uh_nstep: int = 30
    uh_kmin_h: float = 1.0
    bounds: Optional[Mapping[str, tuple]] = None
    snow: str = "degree_day"

    def __post_init__(self):
        if not 0 < self.dt_hours < float("inf"):
            raise ValueError(f"dt_hours must be positive and finite: {self.dt_hours}")
        if not isinstance(self.uh_nstep, int) or self.uh_nstep < 1:
            raise ValueError(f"uh_nstep must be an integer of at least 1: {self.uh_nstep!r}")
        if not self.uh_kmin_h > 0:
            raise ValueError(f"uh_kmin_h must be positive: {self.uh_kmin_h}")
        if self.snow not in SNOW_SCHEMES:
            raise ValueError(f"snow must be one of {SNOW_SCHEMES}: {self.snow!r}")


def state_names(config=None):
    """The states a configuration carries: :data:`STATE_NAMES` or :data:`SNOW17_STATE_NAMES`."""
    snow = "degree_day" if config is None else config.snow
    return SNOW17_STATE_NAMES if snow == "snow17" else STATE_NAMES


def initial_states(params, dtype=None, config=None):
    """Spin-up seeds: no snow, empty canopy and fast stores, soil half full, aquifer at 30 %.

    Returns a dict keyed by :func:`state_names`. Discard a warm-up period instead of tuning these.
    """
    wm = params["wm"]
    z = jnp.zeros(jnp.shape(wm), jnp.result_type(wm) if dtype is None else dtype)
    st = {"canopy": z, "sm": 0.5 * wm, "gw": 0.3 * params["hmaxaq"], "fast": z}
    snow = {k: z for k in state_names(config)[:-4]}
    return {**snow, **st}


def day_of_year(dates):
    """Day of the year (1-366) of each date; the ``doy`` input of the Snow-17 configuration."""
    d = np.asarray(dates).astype("datetime64[D]")
    return (d - d.astype("datetime64[Y]")).astype(int) + 1


def snow_inputs(doy, elev_m, n_steps, dtype):
    """The extra inputs of the Snow-17 configuration: seasonal melt weight and elevation."""
    if doy is None or elev_m is None:
        raise ValueError("the Snow-17 configuration needs doy (day of the year of every step) and "
                         "elev_m (mean elevation of every unit, in the parameters)")
    doy = jnp.asarray(doy)
    if doy.shape != (n_steps,):
        raise ValueError(f"doy must have shape ({n_steps},): {doy.shape}")
    return {"sv": seasonal_melt_weight(doy).astype(dtype), "elev_m": jnp.asarray(elev_m, dtype)}


def default_unroll():
    """Scan steps fused per loop iteration: 8 on an accelerator, 1 on the CPU."""
    return 1 if jax.default_backend() == "cpu" else 8


def _below_snow(p, capacity, dt_hours, fluxes, liquid, PET_t, wt, sm, gw, qs):
    """Interception, soil column, aquifer and fast reservoir for one step (both snow schemes)."""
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
    flux = {"et_canopy": et_canopy, "et_soil": soil[4], "runoff": q,
            "loss": (release + slow) - q} if fluxes else None
    return q, wt, sm, gw, qs, flux


def _make_step(p, capacity, dt_hours, fluxes):
    def step(carry, x):
        swe, wt, sm, gw, qs = carry
        P_t, TA_t, PET_t = x
        if fluxes:
            stored = swe + wt + sm + gw + qs
        liquid, swe = snow_step(swe, P_t, TA_t, p["tsnow"], p["ddf"], dt_hours)
        q, wt, sm, gw, qs, flux = _below_snow(p, capacity, dt_hours, fluxes, liquid, PET_t,
                                              wt, sm, gw, qs)
        if fluxes:
            storage = swe + wt + sm + gw + qs
            return (swe, wt, sm, gw, qs), (q, {
                "precip": P_t, **flux, "storage": storage, "storage_change": storage - stored})
        return (swe, wt, sm, gw, qs), q

    return step


def _make_step_snow17(p, capacity, dt_hours, fluxes, patm):
    def step(carry, x):
        wi, wq, ati, deficit, wt, sm, gw, qs = carry
        P_t, TA_t, PET_t, sv_t = x
        if fluxes:
            stored = wi + wq + wt + sm + gw + qs
        liquid, wi, wq, ati, deficit, correction = snow17_step(
            wi, wq, ati, deficit, P_t, TA_t, sv_t, patm, p["scf"], p["mfmax"], p["mfmin"],
            p["uadj"], p["pxtemp"], dt_hours)
        q, wt, sm, gw, qs, flux = _below_snow(p, capacity, dt_hours, fluxes, liquid, PET_t,
                                              wt, sm, gw, qs)
        new = (wi, wq, ati, deficit, wt, sm, gw, qs)
        if fluxes:
            storage = wi + wq + wt + sm + gw + qs
            return new, (q, {"precip": P_t, "snow_correction": correction, **flux,
                             "storage": storage, "storage_change": storage - stored})
        return new, q

    return step


def _run(p, area_km2, P, TA, PET, aux=None, *, dt_hours, uh_nstep, uh_kmin_h, fluxes, remat,
         unroll, snow="degree_day"):
    if snow == "snow17":
        st = initial_states(p, P.dtype, CrestConfig(snow="snow17"))
        carry = tuple(st[k] for k in SNOW17_STATE_NAMES)
        step = _make_step_snow17(p, p["ft"] * p["wm"], dt_hours, fluxes,
                                 atmospheric_pressure_mb(aux["elev_m"]))
        xs = (P, TA, PET, aux["sv"])
    else:
        st = initial_states(p, P.dtype)
        carry = tuple(st[k] for k in STATE_NAMES)
        step = _make_step(p, p["ft"] * p["wm"], dt_hours, fluxes)
        xs = (P, TA, PET)
    if remat is True or remat == 1:
        step = jax.checkpoint(step)
        _, out = jax.lax.scan(step, carry, xs, unroll=unroll)
    elif remat:                                  # states stored every `remat` steps only
        out = _segmented_scan(step, carry, xs, int(remat), unroll)
    else:
        _, out = jax.lax.scan(step, carry, xs, unroll=unroll)
    runoff, flux = out if fluxes else (out, None)
    lag = geomorphic_lag_hours(area_km2)
    w = gamma_uh(p["nshape"], lag * p["kmult"], uh_nstep, dt_hours, uh_kmin_h)
    q = convolve_uh(runoff, w)
    return (q, flux) if fluxes else q


def _segmented_scan(step, carry, xs, k, unroll):
    """``lax.scan`` over segments of ``k`` steps, each segment rematerialised in the backward pass.

    Only the states at segment boundaries are stored, so the memory of a gradient grows with
    ``T / k`` rather than ``T``, at the cost of one more forward pass.
    """
    T = jax.tree_util.tree_leaves(xs)[0].shape[0]
    nseg, rem = divmod(T, k)

    @jax.checkpoint
    def segment(c, x):
        return jax.lax.scan(step, c, x, unroll=unroll)

    if nseg <= 1:
        # one segment: no outer loop (an outer scan of length one followed by the unit-hydrograph
        # convolution was miscompiled by XLA 0.12 on the CPU)
        return segment(carry, xs)[1]
    head = jax.tree_util.tree_map(lambda a: a[:nseg * k].reshape((nseg, k) + a.shape[1:]), xs)
    carry, out = jax.lax.scan(segment, carry, head)
    out = jax.tree_util.tree_map(lambda a: a.reshape((nseg * k,) + a.shape[2:]), out)
    if rem:
        tail = jax.tree_util.tree_map(lambda a: a[nseg * k:], xs)
        carry, out_tail = jax.lax.scan(step, carry, tail, unroll=unroll)
        out = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), out, out_tail)
    return out


@lru_cache(maxsize=None)
def _compiled(dt_hours, uh_nstep, uh_kmin_h, fluxes, remat, unroll, snow="degree_day"):
    # inline=True: inside an enclosing jit/grad the model is traced into the caller's graph
    return jax.jit(partial(_run, dt_hours=dt_hours, uh_nstep=uh_nstep, uh_kmin_h=uh_kmin_h,
                           fluxes=fluxes, remat=remat, unroll=unroll, snow=snow), inline=True)


def simulate(precip, tair, pet, params, config=None, *, doy=None, return_fluxes=False,
             remat=False, unroll=None):
    """Run the model.

    Parameters
    ----------
    precip, tair, pet
        ``(T, N)`` arrays: precipitation [mm/step], air temperature [degC], potential
        evaporation [mm/step]. Finite everywhere; fill gaps before simulating.
    params
        Dict of the parameters of the configuration (:func:`dcrest.jax.parameter_names`) as
        ``(N,)`` arrays, plus ``area_km2`` and, for Snow-17, ``elev_m``.
    config
        A :class:`CrestConfig`; ``None`` is the daily default. For a stored set use
        :func:`dcrest.jax.config_from_meta`.
    doy
        ``(T,)`` day of the year of every step (:func:`day_of_year`); Snow-17 only.
    return_fluxes
        Also return a dict of ``(T, N)`` arrays that closes the water balance of every step:
        ``precip = et_canopy + et_soil + runoff + loss + storage_change``. ``et_canopy`` is the
        evaporation from the interception store, ``et_soil`` that from the input, the soil and
        the aquifer, ``runoff`` the water entering the unit hydrograph, ``loss`` the fraction
        ``lf`` removed before it, ``storage`` the water stores summed at the end of the step.
        With Snow-17, ``snow_correction`` (the water added by ``scf``) joins ``precip`` on the
        input side.
    remat
        ``True``: recompute each step in the backward pass instead of storing its intermediates
        (``jax.checkpoint``); use it when differentiating long series of many units. An integer
        ``k > 1`` stores the states only every ``k`` steps and recomputes each segment, for
        batches too large for the first option (as ``checkpoint_every`` of the PyTorch API).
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
    names = parameter_names(cfg)
    snow17 = cfg.snow == "snow17"
    missing = [k for k in names + ("area_km2",) + (("elev_m",) if snow17 else ())
               if k not in params]
    if missing:
        raise KeyError(f"missing parameters: {missing}")
    dtype = precip.dtype
    p = {k: jnp.asarray(params[k], dtype) for k in names}
    area = jnp.asarray(params["area_km2"], dtype)
    bad = [k for k in names if p[k].shape != (precip.shape[1],)]
    if bad or area.shape != (precip.shape[1],):
        raise ValueError(f"every parameter must have shape ({precip.shape[1]},) to match the "
                         f"forcing; check {bad or ['area_km2']}")
    aux = snow_inputs(doy, params.get("elev_m"), precip.shape[0], dtype) if snow17 else {}
    fn = _compiled(float(cfg.dt_hours), int(cfg.uh_nstep), float(cfg.uh_kmin_h),
                   bool(return_fluxes), remat if isinstance(remat, bool) else int(remat),
                   default_unroll() if unroll is None else int(unroll), cfg.snow)
    return fn(p, area, precip, tair.astype(dtype), pet.astype(dtype), aux)


__all__ = ["CrestConfig", "STATE_NAMES", "SNOW17_STATE_NAMES", "SNOW_SCHEMES", "state_names",
           "initial_states", "day_of_year", "snow_inputs", "simulate", "default_unroll"]
