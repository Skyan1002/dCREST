"""Parameters: names, calibration bounds, starting values, transforms.

``BOUNDS`` and ``DEFAULTS`` are the calibration ranges and starting values of Table 2 of the
dCREST paper, the ranges the released dCREST-CAMELS v1.0 sets were fitted under: sixteen
parameters with the degree-day snow scheme. The Snow-17 configuration
(``CrestConfig(snow="snow17")``) replaces ``tsnow`` and ``ddf`` by the five parameters of
``SNOW17_BOUNDS`` (nineteen in all); :func:`parameter_names` and :func:`resolve_bounds` give the
set of a configuration. (The PyTorch module ``dcrest.params`` keeps narrower package defaults for
four parameters and reads the ranges of a released set from its file; here there is one table.)
"""
import jax
import jax.numpy as jnp
import numpy as np

#: Physical bounds; the order is the canonical parameter order.
BOUNDS = {
    "tsnow":  (-2.0, 3.0),      # rain/snow air-temperature threshold [degC]
    "ddf":    (1.0, 8.0),       # degree-day melt factor [mm/degC/day]
    "ft":     (0.0, 0.95),      # interception capacity as a fraction of wm [-]
    "wm":     (1.0, 2000.0),    # mean soil water capacity [mm]
    "b":      (0.01, 10.0),     # exponent of the infiltration-capacity curve [-]
    "im":     (0.0, 0.5),       # impervious fraction [-]
    "ke":     (0.2, 2.5),       # PET multiplier [-]
    "fc":     (0.0, 5.0),       # interflow rate [mm/h]
    "ksoil":  (0.0, 0.5),       # soil -> aquifer drainage rate [1/day]
    "hmaxaq": (5.0, 6000.0),    # aquifer capacity [mm]
    "gwc":    (0.01, 5.0),      # baseflow coefficient [mm/day]
    "gwe":    (0.5, 9.0),       # baseflow exponent [-]
    "qc":     (0.05, 1.0),      # fast-reservoir release rate [1/day]
    "lf":     (0.0, 0.5),       # loss fraction [-]
    "nshape": (1.0, 8.0),       # shape of the Gamma unit hydrograph [-]
    "kmult":  (0.1, 4.0),       # multiplier on the geomorphic lag [-]
}
PARAM_NAMES = tuple(BOUNDS)

#: Snow-17 parameters (ranges of Newman et al., 2015): gauge-catch correction of snowfall [-],
#: maximum and minimum melt factor [mm degC-1 per 6 h], wind function of rain-on-snow melt
#: [mm mb-1 per 6 h], and the rain/snow temperature [degC].
SNOW17_BOUNDS = {"scf": (0.1, 5.0), "mfmax": (0.8, 3.0), "mfmin": (0.01, 0.79),
                 "uadj": (0.01, 0.4), "pxtemp": (-1.0, 3.0)}
SNOW17_NAMES = tuple(PARAM_NAMES[2:]) + tuple(SNOW17_BOUNDS)

#: Starting values of a calibration (Table 2; Snow-17 values as in Newman et al., 2015).
DEFAULTS = {"tsnow": 0.5, "ddf": 3.0, "ft": 0.1, "wm": 200.0, "b": 1.0, "im": 0.05, "ke": 1.0,
            "fc": 0.5, "ksoil": 0.05, "hmaxaq": 500.0, "gwc": 0.5, "gwe": 3.0, "qc": 0.3,
            "lf": 0.05, "nshape": 2.0, "kmult": 0.6,
            "scf": 1.0, "mfmax": 1.5, "mfmin": 0.3, "uadj": 0.05, "pxtemp": 1.0}


def snow_scheme(config=None):
    """``"degree_day"`` (default) or ``"snow17"``."""
    return "degree_day" if config is None else getattr(config, "snow", "degree_day")


def resolve_bounds(config=None):
    """Calibration ranges of a configuration, in parameter order.

    ``config.bounds`` if the configuration carries ranges (a stored set does), else
    :data:`BOUNDS` for the degree-day scheme and, for Snow-17, :data:`BOUNDS` without ``tsnow`` and
    ``ddf`` followed by :data:`SNOW17_BOUNDS`.
    """
    b = None if config is None else getattr(config, "bounds", None)
    if b is not None:
        return {k: (float(v[0]), float(v[1])) for k, v in b.items()}
    if snow_scheme(config) == "snow17":
        return {k: BOUNDS[k] if k in BOUNDS else SNOW17_BOUNDS[k] for k in SNOW17_NAMES}
    return dict(BOUNDS)


def parameter_names(config=None):
    """Names of the calibrated parameters of a configuration, in order (16 or 19)."""
    return tuple(resolve_bounds(config))


def to_physical(raw, bounds=None):
    """Unconstrained values -> physical values: ``lo + (hi - lo) sigmoid(raw)``."""
    b = BOUNDS if bounds is None else bounds
    return {k: b[k][0] + (b[k][1] - b[k][0]) * jax.nn.sigmoid(raw[k]) for k in raw if k in b}


def to_raw(physical, bounds=None):
    """Physical values -> unconstrained (logit) values; keys without bounds are dropped."""
    b = BOUNDS if bounds is None else bounds
    out = {}
    for k, v in physical.items():
        if k in b:
            lo, hi = b[k]
            u = jnp.clip((jnp.asarray(v) - lo) / (hi - lo), 1e-6, 1 - 1e-6)
            out[k] = jnp.log(u / (1 - u))
    return out


def default_raw(n_units, bounds=None, dtype=np.float32):
    """The starting values in unconstrained form, one row per unit (NumPy arrays)."""
    b = BOUNDS if bounds is None else bounds
    raw = {}
    for k in b:
        lo, hi = b[k]
        u = float(np.clip((DEFAULTS[k] - lo) / (hi - lo), 1e-4, 1 - 1e-4))
        raw[k] = np.full(n_units, np.log(u / (1 - u)), dtype)
    return raw


def default_parameters(n_units, area_km2, dtype=None, *, config=None, elev_m=None):
    """A parameter dict at the starting values for ``n_units`` units, with ``area_km2``.

    Uncalibrated: every unit gets the same values. Handy for smoke tests and twins. For the
    Snow-17 configuration pass ``config`` and the mean elevation ``elev_m`` [m] of each unit.
    """
    dtype = jnp.zeros(()).dtype if dtype is None else dtype
    out = {k: jnp.full((n_units,), DEFAULTS[k], dtype) for k in parameter_names(config)}
    out["area_km2"] = jnp.broadcast_to(jnp.asarray(area_km2, dtype), (n_units,))
    if snow_scheme(config) == "snow17":
        if elev_m is None:
            raise ValueError("the Snow-17 configuration needs elev_m, the mean elevation of each unit")
        out["elev_m"] = jnp.broadcast_to(jnp.asarray(elev_m, dtype), (n_units,))
    return out


def stack(params, names=PARAM_NAMES):
    """Parameter dict -> NumPy array ``(N, P)`` with columns in ``names`` order."""
    return np.stack([np.asarray(params[k]) for k in names], -1)


def unstack(array, area_km2=None, names=PARAM_NAMES, elev_m=None):
    """Array ``(N, P)`` -> parameter dict of NumPy arrays (plus ``area_km2``, ``elev_m`` if given)."""
    array = np.asarray(array)
    out = {k: array[..., i] for i, k in enumerate(names)}
    if area_km2 is not None:
        out["area_km2"] = np.asarray(area_km2)
    if elev_m is not None:
        out["elev_m"] = np.asarray(elev_m)
    return out


__all__ = ["PARAM_NAMES", "BOUNDS", "DEFAULTS", "SNOW17_BOUNDS", "SNOW17_NAMES", "to_raw",
           "to_physical", "default_raw", "default_parameters", "resolve_bounds", "parameter_names",
           "snow_scheme", "stack", "unstack"]
