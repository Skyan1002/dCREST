"""dcrest.jax — dCREST in JAX: the model, its calibration and its checks, without PyTorch.

The same daily lumped model as the PyTorch API of this package (snow, interception, CREST soil
column, aquifer, fast reservoir, loss, Gamma unit hydrograph; sixteen parameters per catchment),
compiled with ``jax.jit``. Needs ``jax`` and ``numpy`` only (``pip install "dcrest[jax]"``).

Quick start
-----------
>>> import numpy as np, dcrest.jax as dj
>>> params = dj.default_parameters(n_units=3, area_km2=[120., 800., 4300.])
>>> rng = np.random.default_rng(0)
>>> P = rng.gamma(0.3, 12.0, (730, 3)).astype("float32")           # mm/day
>>> T = np.full((730, 3), 10.0, "float32")                         # degC
>>> E = np.full((730, 3), 3.0, "float32")                          # mm/day
>>> Q = dj.simulate(P, T, E, params)                               # (730, 3), mm/day

Released parameters (load the configuration from the file, never a bare ``CrestConfig()``)
>>> params, meta = dj.load_parameters("camels/dCREST_CAMELS_v1.0_daymet665.npz")  # doctest: +SKIP
>>> Q = dj.simulate(P, T, E, params, dj.config_from_meta(meta))                   # doctest: +SKIP

Calibration (six Adam starts side by side) and the zero-gradient check
>>> res = dj.calibrate(P, T, E, obs, area_km2, mask=mask)                         # doctest: +SKIP
>>> best, start = dj.select_best(res)                                             # doctest: +SKIP
>>> dead = dj.zero_gradient_flags(P, T, E, obs, best, mask=mask)                  # doctest: +SKIP

See ``docs/jax.md``.
"""
from . import calibrate as _calibrate_module  # noqa: F401
from . import diagnostics, io, kernels, metrics, model, params, routing, sce
from .calibrate import AdamSchedule, CalibrationResult, calibrate, nse_loss, select_best
from .diagnostics import water_balance, zero_gradient_flags
from .io import config_from_meta, load_parameters, save_parameters
from .kernels import aquifer_step, interception_step, reservoir_step, snow_step, soil_step
from .metrics import kge, nse, summary
from .model import STATE_NAMES, CrestConfig, initial_states, simulate
from .params import BOUNDS, DEFAULTS, PARAM_NAMES, default_parameters, to_physical, to_raw
from .routing import convolve_uh, gamma_uh, geomorphic_lag_hours
from .sce import SCEResult, sce_ua

__all__ = [
    "simulate", "CrestConfig", "initial_states", "STATE_NAMES",
    "PARAM_NAMES", "BOUNDS", "DEFAULTS", "to_raw", "to_physical", "default_parameters",
    "snow_step", "interception_step", "soil_step", "aquifer_step", "reservoir_step",
    "geomorphic_lag_hours", "gamma_uh", "convolve_uh",
    "nse", "kge", "summary",
    "nse_loss", "AdamSchedule", "CalibrationResult", "calibrate", "select_best",
    "sce_ua", "SCEResult",
    "zero_gradient_flags", "water_balance",
    "load_parameters", "save_parameters", "config_from_meta",
    "kernels", "routing", "params", "model", "metrics", "sce", "io", "diagnostics",
]
