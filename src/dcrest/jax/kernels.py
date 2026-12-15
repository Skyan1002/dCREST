"""Per-step process kernels of dCREST in JAX.

Each kernel is a pure function of arrays: (states, inputs, parameters) in, (fluxes, new states)
out. Fluxes are mm per step, states are mm, the trailing dimension is the modelling unit, and
units never interact. Equation numbers refer to ``docs/model.md``.

Clamps are written with ``jnp.where`` so that their subgradient at the bound is the one of
``torch.clamp`` (the bound belongs to the pass-through side); ``jnp.minimum``/``jnp.maximum``
split ties evenly, as their torch counterparts do. The arithmetic and its order follow the
PyTorch implementation of the package, with which the tests compare discharge in double
precision.
"""
import jax
import jax.numpy as jnp


def clamp_min(x, lo):
    """``max(x, lo)`` with derivative 1 at ``x == lo`` (``torch.clamp(x, min=lo)``)."""
    return jnp.where(x >= lo, x, lo)


def clamp_max(x, hi):
    """``min(x, hi)`` with derivative 1 at ``x == hi`` (``torch.clamp(x, max=hi)``)."""
    return jnp.where(x <= hi, x, hi)


def safe_pow(base, exponent):
    """``base ** exponent`` with the base held 1e-9 above zero, so the derivative stays finite."""
    return jnp.power(clamp_min(base, 0.0) + 1e-9, exponent)


def snow_step(swe, precip, tair, tsnow, ddf, dt_hours=24.0):
    """Degree-day snow (model.md, Sect. 1).

    ``snowfall = P if tair < tsnow else 0``; ``melt = min(swe + snowfall, ddf k_d (tair - tsnow)+)``.
    Returns ``(liquid, swe_new)`` with ``liquid = rain + melt``.
    """
    kd = dt_hours / 24.0
    cold = tair < tsnow
    snowfall = jnp.where(cold, precip, jnp.zeros_like(precip))
    rain = precip - snowfall
    melt = jnp.minimum(swe + snowfall, ddf * kd * clamp_min(tair - tsnow, 0.0))
    swe = swe + snowfall - melt
    return rain + melt, swe


#: Fixed Snow-17 constants (Anderson, 2006; as in EF5's ``Snow17Model.cpp``): negative melt factor
#: [mm degC-1 per 6 h], weight of the antecedent temperature index per 6 h, melt base temperature
#: [degC], liquid-water holding capacity of the pack [-]; and the half-width [degC] of the smooth
#: rain/snow transition around ``pxtemp``.
SNOW17_NMF, SNOW17_TIPM, SNOW17_MBASE, SNOW17_PLWHC, SNOW17_TAU = 0.15, 0.1, 0.0, 0.04, 0.5


def seasonal_melt_weight(doy):
    """Seasonal weight of the Snow-17 melt factor, ``0.5 sin(2 pi (doy - 81) / 366) + 0.5``.

    ``doy`` is the day of the year (1-366). The weight is 1 near the June solstice, when the melt
    factor is ``mfmax``, and 0 near the December solstice (``mfmin``). Anderson's (2006) form;
    EF5 evaluates ``sin((doy - 81 * 2 pi) / 366)``, which has no seasonal cycle.
    """
    return 0.5 * jnp.sin(2.0 * jnp.pi * (jnp.asarray(doy) - 81.0) / 366.0) + 0.5


def atmospheric_pressure_mb(elev_m):
    """Mean atmospheric pressure [mb] at elevation ``elev_m`` [m] (Anderson, 2006)."""
    e = clamp_min(jnp.asarray(elev_m), 0.0) / 100.0
    return 33.86 * (29.9 - 0.335 * e + 0.00022 * e ** 2.4)


def snow17_step(wi, wq, ati, deficit, precip, tair, sv, patm, scf, mfmax, mfmin, uadj, pxtemp,
                dt_hours=24.0):
    """Snow-17 (Anderson, 2006) as coded in EF5's ``Snow17Model.cpp`` (model.md, Sect. 1b).

    States: ice water equivalent ``wi`` and liquid water ``wq`` of the pack [mm], antecedent
    temperature index ``ati`` [degC] and heat deficit ``deficit`` [mm]. Snowfall is the fraction
    ``sigmoid((pxtemp - tair) / 0.5)`` of precipitation, multiplied by the gauge-catch correction
    ``scf``; melt follows the rain-on-snow energy balance on days with more than 0.25 mm per hour
    of rain and the seasonal melt factor between ``mfmin`` and ``mfmax`` otherwise (``sv`` from
    :func:`seasonal_melt_weight`, ``patm`` from :func:`atmospheric_pressure_mb`). Departing from
    the EF5 code, the rain/snow split is smooth so that ``pxtemp`` receives a gradient, the
    seasonal term has Anderson's form, and a ripening pack keeps ``plwhc * deficit`` of liquid
    water as well as its capacity before refreezing, so that the step conserves water.

    Returns ``(outflow, wi, wq, ati, deficit, correction)``: the water leaving the pack (rain and
    melt), the new states, and ``correction = precip * snow fraction * (scf - 1)``, the water
    added by ``scf`` (needed to close the balance).
    """
    zero = jnp.zeros_like(tair)
    sh = dt_hours / 6.0
    tipm_dt = 1.0 - (1.0 - SNOW17_TIPM) ** sh
    mf = sh * (sv * (mfmax - mfmin) + mfmin)
    f_snow = jax.nn.sigmoid((pxtemp - tair) / SNOW17_TAU)
    snowfall = precip * f_snow * scf
    rain = (1.0 - f_snow) * precip
    correction = precip * f_snow * (scf - 1.0)
    wi = wi + snowfall
    cold = tair < 0.0
    t_snow = jnp.where(cold, tair, zero)
    dhd_snow = jnp.where(cold, -(t_snow * snowfall) / (80.0 / 0.5), zero)
    t_rain = jnp.where(cold, jnp.ones_like(tair), tair)
    ati = jnp.where(snowfall > 1.5 * dt_hours, t_snow, ati + tipm_dt * (tair - ati))
    ati = clamp_max(ati, 0.0)
    dhd_t = SNOW17_NMF * sh * (mf / mfmax) * (ati - t_snow)
    e_sat = 2.7489e8 * jnp.exp(-4278.63 / (tair + 242.792))
    ros = rain > 0.25 * dt_hours
    m1 = clamp_min(6.12e-10 * dt_hours * ((tair + 273.0) ** 4 - 273.0 ** 4), 0.0)
    m2 = clamp_min(0.0125 * rain * t_rain, 0.0)
    m3 = clamp_min(8.5 * uadj * sh * ((0.9 * e_sat - 6.11) + 0.00057 * patm * tair), 0.0)
    melt_ros = jnp.where(ros, m1 + m2 + m3, zero)
    melt_dry = jnp.where((~ros) & (tair > SNOW17_MBASE),
                         mf * (tair - SNOW17_MBASE) + 0.0125 * rain * t_rain, zero)
    melt = clamp_min(melt_ros + melt_dry, 0.0)
    partial = melt < wi
    melt = jnp.where(partial, melt, wi + wq)
    wi = jnp.where(partial, wi - melt, zero)
    qw = melt + rain
    wqx = SNOW17_PLWHC * wi
    deficit = clamp_min(deficit + dhd_snow + dhd_t, 0.0)
    deficit = jnp.minimum(deficit, 0.33 * wi)
    ripe = (qw + wq) > (deficit * (1.0 + SNOW17_PLWHC) + wqx)
    melting = qw >= deficit
    excess = qw + wq - wqx - deficit * (1.0 + SNOW17_PLWHC)
    wq_pack = jnp.where(ripe, wqx + SNOW17_PLWHC * deficit,
                        jnp.where(melting, wq + qw - deficit, wq))
    wi_pack = jnp.where(ripe | melting, wi + deficit, wi + qw)
    deficit_pack = jnp.where(ripe | melting, zero, deficit - qw)
    has_snow = wi > 0.0
    outflow = jnp.where(has_snow, jnp.where(ripe, excess, zero), qw)
    wq = jnp.where(has_snow, wq_pack, zero)
    wi = jnp.where(has_snow, wi_pack, wi)
    deficit = jnp.where(has_snow, deficit_pack, deficit)
    ati = jnp.where(deficit == 0.0, zero, ati)
    return outflow, wi, wq, ati, deficit, correction


def interception_step(canopy, liquid, pet, ke, capacity):
    """Interception store of capacity ``ft * wm`` (model.md, Sect. 2).

    ``fill = min(L, (C - W)+)``; ``ET_canopy = min(ke PET, W)``; the demand left over is handed
    to the soil divided by ``ke`` because the soil kernel multiplies by ``ke`` again.
    Returns ``(liquid_to_soil, pet_to_soil, canopy_new, et_canopy)``.
    """
    fill = jnp.minimum(liquid, clamp_min(capacity - canopy, 0.0))
    canopy = canopy + fill
    liquid = liquid - fill
    demand = ke * pet
    et_canopy = jnp.minimum(demand, canopy)
    canopy = jnp.minimum(clamp_min(canopy - et_canopy, 0.0), capacity)
    pet_soil = clamp_min(demand - et_canopy, 0.0) / clamp_min(ke, 1e-3)
    return liquid, pet_soil, canopy, et_canopy


def soil_step(sm, gw, liquid, pet, wm, b, im, ke, fc, hmaxaq, dt_hours=24.0, return_et=False):
    """EF5 CREST soil column (model.md, Sect. 3: wet and dry branches).

    Wet step (``liquid > ke pet``): the surplus is split by the impervious fraction ``im`` and the
    variable-infiltration-capacity curve with exponent ``b``; the excess ``R`` is divided into
    interflow ``min(R, temX)`` and overland flow, with ``temX = (SM + SM') / (2 wm) fc dt``.
    Dry step: the soil evaporates ``min((ke pet - liquid) SM / wm, SM)`` and the demand still
    unmet is drawn from the aquifer in proportion to its filling, ``min(unmet gw / hmaxaq, gw)``.

    Returns ``(overland, interflow, sm_new, aquifer_et)``: ``sm_new`` is the soil storage before
    drainage to the aquifer (:func:`aquifer_step` takes that), ``aquifer_et`` the evaporation to
    subtract from the aquifer. With ``return_et`` a fifth value follows: the evaporation of the
    step from the input, the soil and the aquifer together.
    """
    precip, adjPET, SM0 = liquid, pet * ke, sm
    precipSoil = (precip - adjPET) * (1.0 - im)
    precipImperv = precip - adjPET - precipSoil
    interflowExcess_w = clamp_min(SM0 - wm, 0.0)
    SM_c = jnp.minimum(SM0, wm)
    sm_lt = SM_c < wm
    Wmaxm = wm * (1.0 + b)
    A = Wmaxm * (1.0 - safe_pow(clamp_min(1.0 - SM_c / wm, 0.0), 1.0 / (1.0 + b)))
    saturated = (precipSoil + A) >= Wmaxm
    R_sat = clamp_min(precipSoil - (wm - SM_c), 0.0)
    b1 = clamp_min(1.0 - A / Wmaxm, 0.0)
    b2 = clamp_min(1.0 - (A + precipSoil) / Wmaxm, 0.0)
    infiltration = jnp.minimum(wm * (safe_pow(b1, 1.0 + b) - safe_pow(b2, 1.0 + b)), precipSoil)
    R_inf = clamp_min(precipSoil - infiltration, 0.0)
    Wo_inf = SM_c + infiltration
    R_lt = jnp.where(saturated, R_sat, R_inf)
    Wo_lt = jnp.where(saturated, jnp.broadcast_to(wm, R_sat.shape), Wo_inf)
    R_w = jnp.where(sm_lt, R_lt, precipSoil)
    Wo_w = jnp.where(sm_lt, Wo_lt, jnp.broadcast_to(wm, R_w.shape))
    temX = (SM_c + Wo_w) / wm / 2.0 * (fc * dt_hours)
    inter_w = jnp.minimum(R_w, temX) + interflowExcess_w
    over_w = R_w - jnp.minimum(R_w, temX) + precipImperv
    interflowExcess_d = clamp_min(SM0 - wm, 0.0)
    SM_cd = jnp.minimum(SM0, wm)
    wetness = SM_cd / wm
    ExcessET = (adjPET - precip) * wetness
    ExcessET_act = jnp.minimum(ExcessET, SM_cd)
    Wo_d = SM_cd - ExcessET_act
    unmet = clamp_min(adjPET - precip - ExcessET_act, 0.0)
    resET_d = jnp.minimum(unmet * gw / hmaxaq, gw)
    wet = precip > adjPET
    over = jnp.where(wet, over_w, jnp.zeros_like(SM0))
    inter = jnp.where(wet, inter_w, interflowExcess_d)
    Wo = jnp.where(wet, Wo_w, Wo_d)
    aquifer_et = jnp.where(wet, jnp.zeros_like(SM0), resET_d)
    if return_et:
        return over, inter, Wo, aquifer_et, jnp.where(wet, adjPET, precip + ExcessET_act + resET_d)
    return over, inter, Wo, aquifer_et


def aquifer_step(gw, sm, aquifer_et, ksoil, hmaxaq, gwc, gwe, dt_hours=24.0):
    """Fill-and-spill aquifer with exponential baseflow (model.md, Sect. 3: aquifer).

    ``soil2gw = min(ksoil k_d SM, SM)`` drains the soil; water above ``hmaxaq`` spills;
    ``base = min(gwc k_d expm1(gwe gw / hmaxaq), gw)``.
    Returns ``(baseflow, spill, sm_new, gw_new)``.
    """
    kd = dt_hours / 24.0
    gw = gw - aquifer_et
    soil2gw = jnp.minimum(ksoil * kd * sm, sm)
    sm = sm - soil2gw
    gw = gw + soil2gw
    spill = clamp_min(gw - hmaxaq, 0.0)
    gw = jnp.minimum(gw, hmaxaq)
    base = jnp.minimum(gwc * kd * jnp.expm1(gwe * clamp_min(gw, 0.0) / hmaxaq), gw)
    gw = gw - base
    return base, spill, sm, gw


def reservoir_step(storage, inflow, qc, dt_hours=24.0):
    """Linear reservoir of the fast pathway (model.md, Sect. 4).

    ``storage += inflow``; ``release = min(qc k_d, 1) storage``. Returns ``(release, storage_new)``.
    """
    kd = dt_hours / 24.0
    storage = storage + inflow
    release = clamp_max(qc * kd, 1.0) * storage
    return release, storage - release


__all__ = ["snow_step", "snow17_step", "seasonal_melt_weight", "atmospheric_pressure_mb",
           "SNOW17_NMF", "SNOW17_TIPM", "SNOW17_MBASE", "SNOW17_PLWHC", "SNOW17_TAU",
           "interception_step", "soil_step", "aquifer_step", "reservoir_step",
           "clamp_min", "clamp_max", "safe_pow"]
