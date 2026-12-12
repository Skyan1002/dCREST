"""Reading and writing parameter sets (NumPy only; the ``.npz`` layout of dcrest 1.0.0).

A file holds one float32 array per parameter and ``area_km2`` (each ``(N,)``), ``ids``, ``pkeys``
(parameter order), ``bounds`` ``(16, 2)``, ``format_version``, the run configuration ``dt_hours``,
``uh_nstep``, ``uh_kmin_h``, and optional ``metric_*`` and ``prov_*`` entries. Files written here
load with ``dcrest.load_parameters`` of the PyTorch API and the other way round.
"""
import os

import numpy as np

from .model import CrestConfig
from .params import BOUNDS, PARAM_NAMES

FORMAT_VERSION = 1


def save_parameters(path, params, ids, *, config=None, bounds=None, metrics=None,
                    provenance=None):
    """Write a parameter set with the metadata needed to simulate it again.

    ``params`` is a dict of ``(N,)`` arrays including ``area_km2``; ``ids`` names the units. The
    bounds written are ``bounds``, else ``config.bounds``, else :data:`dcrest.jax.BOUNDS`.
    ``metrics`` (name -> per-unit array) and ``provenance`` (name -> text) are stored as
    ``metric_<name>`` and ``prov_<name>``. Returns ``path``.
    """
    b = bounds if bounds is not None else getattr(config, "bounds", None)
    b = dict(BOUNDS if b is None else b)
    missing = [k for k in tuple(b) + ("area_km2",) if k not in params]
    if missing:
        raise KeyError(f"parameters missing from the set being saved: {missing}")
    arrays = {k: np.asarray(params[k], np.float32) for k in b}
    arrays["area_km2"] = np.asarray(params["area_km2"], np.float32)
    if len(ids) != len(arrays["area_km2"]):
        raise ValueError(f"{len(ids)} ids for {len(arrays['area_km2'])} units")
    meta = {"ids": np.asarray([str(i) for i in ids]), "pkeys": np.asarray(list(b)),
            "bounds": np.asarray([[b[k][0], b[k][1]] for k in b], np.float64),
            "format_version": np.asarray(FORMAT_VERSION)}
    if config is not None:
        meta["dt_hours"] = np.asarray(float(config.dt_hours))
        meta["uh_nstep"] = np.asarray(int(config.uh_nstep))
        meta["uh_kmin_h"] = np.asarray(float(config.uh_kmin_h))
    for k, v in (metrics or {}).items():
        meta[f"metric_{k}"] = np.asarray(v)
    for k, v in (provenance or {}).items():
        meta[f"prov_{k}"] = np.asarray(str(v))
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez_compressed(path, **arrays, **meta)
    return path


def load_parameters(path, subset=None):
    """Load a parameter set. Returns ``(params, meta)``.

    ``params`` is a dict of float32 NumPy arrays ``(N,)``: the parameters and ``area_km2``.
    ``meta`` holds ``ids``, ``bounds``, ``dt_hours``, ``uh_nstep``, ``uh_kmin_h`` and every
    ``metric_*`` / ``prov_*`` entry of the file. ``subset`` selects and orders units by id.
    Simulate with ``config_from_meta(meta)``, not with a bare ``CrestConfig()``.
    """
    z = np.load(path, allow_pickle=True)
    keys = [str(k) for k in z["pkeys"]] if "pkeys" in z.files else list(PARAM_NAMES)
    ids = np.asarray([str(i) for i in z["ids"]])
    n_all, idx = len(ids), slice(None)
    if subset is not None:
        pos = {b: i for i, b in enumerate(ids)}
        miss = [str(b) for b in subset if str(b) not in pos]
        if miss:
            raise KeyError(f"{len(miss)} requested ids not in {path}: {miss[:5]}")
        idx = np.asarray([pos[str(b)] for b in subset], int)
        ids = ids[idx]
    params = {k: np.asarray(z[k], np.float32)[idx] for k in keys + ["area_km2"]}
    meta = {"ids": ids, "path": path}
    if "bounds" in z.files:
        meta["bounds"] = {k: tuple(map(float, r)) for k, r in zip(keys, np.asarray(z["bounds"]))}
    for k in ("dt_hours", "uh_nstep", "uh_kmin_h", "format_version"):
        if k in z.files:
            v = float(np.asarray(z[k]))
            meta[k] = None if (k == "uh_kmin_h" and np.isnan(v)) else v
    for k in z.files:
        if k.startswith(("metric_", "prov_")):
            v = np.asarray(z[k])
            # per-unit diagnostics follow the subset; provenance scalars do not
            meta[k] = v[idx] if (v.ndim == 1 and len(v) == n_all) else v
    return params, meta


def config_from_meta(meta, **overrides):
    """The :class:`dcrest.jax.CrestConfig` a stored set was calibrated with.

    A stored ``uh_kmin_h`` of ``None`` (sets older than 1.0) means the legacy limit of half a step.
    """
    kw = {}
    if "dt_hours" in meta:
        kw["dt_hours"] = float(meta["dt_hours"])
    if "uh_nstep" in meta:
        kw["uh_nstep"] = int(meta["uh_nstep"])
    if "uh_kmin_h" in meta:
        kw["uh_kmin_h"] = (0.5 * kw.get("dt_hours", 24.0) if meta["uh_kmin_h"] is None
                           else float(meta["uh_kmin_h"]))
    if meta.get("bounds"):
        kw["bounds"] = meta["bounds"]
    kw.update(overrides)
    return CrestConfig(**kw)


__all__ = ["load_parameters", "save_parameters", "config_from_meta", "FORMAT_VERSION"]
