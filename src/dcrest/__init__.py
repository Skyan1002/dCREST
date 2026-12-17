"""dcrest — dCREST v1.0, a differentiable implementation of CREST.

CREST (Coupled Routing and Excess Storage) is the hydrologic model behind the
EF5 operational forecasting system. dCREST v1.0 is written in JAX
(:mod:`dcrest.jax`): the simulation of all catchments, its derivative and the
optimiser update are compiled into one program, so gradient-based calibration
of hundreds of catchments takes minutes on one GPU. The same model in PyTorch
is kept as an optional implementation; it is the API of this top-level module,
loaded on first use, so ``import dcrest`` and ``import dcrest.jax`` work
without PyTorch installed.

Discharge is differentiable with respect to both the parameters and the
meteorological forcing, so parameters can be calibrated by gradient descent
over thousands of catchments at once, and the model can be *inverted*: held
fixed while the input is solved for.

Quick start (JAX)
-----------------
>>> import jax.numpy as jnp, dcrest.jax as dj
>>> params = dj.default_parameters(3, [120., 800., 4300.])
>>> P = jnp.full((365, 3), 5.0)          # mm/day
>>> T = jnp.full((365, 3), 10.0)         # degC
>>> E = jnp.full((365, 3), 3.0)          # mm/day
>>> dj.simulate(P, T, E, params).shape
(365, 3)

``dj.calibrate`` runs the batched Adam calibration and ``dj.sce_ua`` the
batched SCE-UA search; ``dj.load_parameters`` with ``dj.config_from_meta``
loads the released CAMELS-US parameter sets (see ``docs/jax.md``).

Optional PyTorch API
--------------------
>>> import torch, dcrest
>>> params = dcrest.default_parameters(n_units=3, area_km2=[120., 800., 4300.])
>>> P = torch.rand(365, 3) * 10          # mm/day
>>> T = 10 + 8 * torch.randn(365, 3)     # degC
>>> E = torch.full((365, 3), 3.0)        # mm/day
>>> Q = dcrest.simulate(P, T, E, params)
>>> Q.shape
torch.Size([365, 3])

PyTorch calibration
-------------------
>>> model = dcrest.CrestLumped(n_units=3, area_km2=[120., 800., 4300.])
>>> opt = torch.optim.Adam(model.parameters(), lr=0.05)
>>> loss = (1 - dcrest.metrics.kge(model(P, T, E), obs)).mean()  # doctest: +SKIP
>>> loss.backward(); opt.step()                                   # doctest: +SKIP
>>> model.gradient_activity()   # any value near 1.0 is a dead parameter

Scope
-----
Lumped: one modelling unit per array column, no lateral coupling, response
translated by a per-unit Gamma unit hydrograph. Cell-to-cell channel routing —
the "coupled routing" half of the full model — is not implemented yet.
"""
import importlib as _importlib
import sys as _sys
import types as _types

__version__ = "1.0.1"

# The PyTorch API, resolved on first access (PEP 562): name -> defining submodule.
_SUBMODULES = ("io", "kernels", "metrics", "model", "params", "routing", "jax")
_NAMES = {
    "CalibrationResult": "calibrate", "CalibrationSchedule": "calibrate",
    "calibrate": "calibrate", "kge_loss": "calibrate", "nse_loss": "calibrate",
    "config_from_meta": "io", "load_parameters": "io", "save_parameters": "io",
    "CrestConfig": "model", "CrestLumped": "model", "LEGACY_CONFIG": "model",
    "STATE_NAMES": "model", "initial_states": "model", "simulate": "model",
    "BOUNDS": "params", "BOUNDS_TENSION": "params", "DEFAULTS": "params",
    "PARAM_NAMES": "params", "gradient_activity": "params",
    "gamma_uh": "routing", "geomorphic_lag_hours": "routing",
}


def _load(submodule):
    try:
        return _importlib.import_module(f"{__name__}.{submodule}")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise ModuleNotFoundError(
                f"dcrest.{submodule} is part of the PyTorch API of dcrest and needs torch "
                "(pip install 'dcrest[torch]'); the JAX API is dcrest.jax", name="torch") from exc
        raise


def __getattr__(name):
    if name in _SUBMODULES:
        return _load(name)
    if name in _NAMES:
        value = getattr(_load(_NAMES[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | {"jax"})


class _Package(_types.ModuleType):
    """``dcrest.calibrate`` is the driver function, as in 1.0.0, also after the submodule of
    the same name has been imported (the import system would rebind it to the module)."""

    def __setattr__(self, name, value):
        if name == "calibrate" and isinstance(value, _types.ModuleType):
            value = value.calibrate
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Package


def default_parameters(n_units: int, area_km2, *, dtype=None, device="cpu",
                       values=None, bounds=None):
    """A physical parameter set at the default values — handy for smoke tests.

    Not a prior and not calibrated: every unit gets the same values.

    Emits exactly the parameters in ``bounds`` (the base 16 by default). Pass
    ``bounds=dcrest.BOUNDS_TENSION`` to include the optional Sacramento-style
    tension parameters; without that the model is the base one, so adding the
    extension can never change existing behaviour by accident.
    """
    import torch as _torch
    from .params import BOUNDS, DEFAULTS
    dtype = _torch.get_default_dtype() if dtype is None else dtype
    names = BOUNDS if bounds is None else bounds
    vals = dict(DEFAULTS)
    if values:
        vals.update(values)
    out = {k: _torch.full((n_units,), float(vals[k]), dtype=dtype, device=device)
           for k in names}
    out["area_km2"] = _torch.as_tensor(area_km2, dtype=dtype, device=device)
    return out


__all__ = [
    "BOUNDS", "BOUNDS_TENSION", "DEFAULTS", "PARAM_NAMES", "STATE_NAMES", "LEGACY_CONFIG",
    "CrestConfig", "CrestLumped", "simulate", "initial_states",
    "default_parameters", "gamma_uh", "geomorphic_lag_hours",
    "gradient_activity", "load_parameters", "save_parameters",
    "config_from_meta", "io", "kernels", "metrics", "params", "routing",
    "calibrate", "CalibrationSchedule", "CalibrationResult", "nse_loss",
    "kge_loss",
    "__version__",
]
