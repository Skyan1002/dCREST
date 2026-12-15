# dcrest.jax

dCREST v1.0: the model, its calibration drivers and its checks in JAX. Same equations as the
optional PyTorch implementation ([model.md](model.md)); needs `jax` and `numpy` only. Every
result of the dCREST paper and the released parameter sets were computed with this package.

## Install

    pip install -e ".[jax]"          # CPU; for a GPU install jax[cuda12] first

`import dcrest` and `import dcrest.jax` do not import PyTorch. Single precision is the default;
for double precision call `jax.config.update("jax_enable_x64", True)` before creating arrays.

## Simulate

Forcing is `(T, N)`, parameters are a dict of `(N,)` arrays that includes `area_km2`, discharge
is `(T, N)` in mm per step. NumPy and JAX arrays are both accepted.

```python
import numpy as np, dcrest.jax as dj

params = dj.default_parameters(n_units=3, area_km2=[120., 800., 4300.])
rng = np.random.default_rng(0)
P = rng.gamma(0.3, 12.0, (730, 3)).astype("float32")     # precipitation, mm/day
T = np.full((730, 3), 10.0, "float32")                   # air temperature, degC
E = np.full((730, 3), 3.0, "float32")                    # potential evaporation, mm/day
Q = dj.simulate(P, T, E, params)                         # (730, 3)
Q, flux = dj.simulate(P, T, E, params, return_fluxes=True)
```

`flux` holds `precip`, `et_canopy`, `et_soil`, `runoff` (into the unit hydrograph), `loss`,
`storage` and `storage_change` per step; they close the water balance, and
`dj.water_balance(P, T, E, params)` returns the relative residual per unit. `simulate` is
compiled on first use for each array shape and can be called inside `jax.jit`, `jax.grad` and
`jax.vmap`. For gradients through long series pass `remat=True` (each step is recomputed in the
backward pass instead of stored).

## Released parameters

```python
params, meta = dj.load_parameters("camels/dCREST_CAMELS_v1.0_daymet665.npz")
cfg = dj.config_from_meta(meta)                          # not a bare CrestConfig()
Q = dj.simulate(P, T, E, params, cfg)                    # forcing (T, 665) of the same catchments
skill = dj.summary(Q, obs, mask)                         # nse, kge, r, alpha, beta, n per unit
```

`load_parameters(path, subset=ids)` selects and orders catchments by gauge id. Start the
simulation three years before the scoring window and exclude the warm-up with `mask`. The files
The released files were calibrated with this package, and `save_parameters` writes the same
layout (the PyTorch implementation reads it too).

## Calibrate

```python
res = dj.calibrate(P, T, E, obs, area_km2, mask=mask)    # six Adam starts, 2,048 steps each
best, start = dj.select_best(res)                        # per unit: the start with the best training NSE
dj.save_parameters("mine.npz", best, ids, config=dj.CrestConfig())
```

The default `AdamSchedule` is the schedule of the paper: four phases of 512 steps at learning
rates 0.05, 0.03, 0.02 and 0.012, each decaying on a cosine to a tenth; phases 2–4 restart from
every unit's best iterate plus noise of 0.60, 0.40 and 0.25 in the unconstrained variables;
start 0 begins at `dj.DEFAULTS`, the others at those values plus noise of 0.5. All starts and
units run in one batch: 6 × 665 catchments over 4,383 days take 165 s plus 46 s of compilation on one free RTX
4500 Ada; one run takes about an hour on eight CPU cores. `res.history_seconds` gives the
wall-clock of every history record. `res.params` is `(starts, N, 16)`, `res.loss` the best training loss `(starts, N)`,
`res.history`, `res.phase_params` and `res.grad0` the loss history, the sets at each phase end
and the first gradient. The loss is `dj.nse_loss`: 1 − NSE with the observed variance floored
at 0.1 mm² d⁻², over units with at least 730 observed days.

`dj.sce_ua(P, T, E, obs, area_km2, mask=mask, n_complexes=8, max_evals=40000)` runs one SCE-UA
search per unit under the same loss and bounds, for comparing optimisers.

## Zero-gradient check

```python
flags = dj.zero_gradient_flags(P, T, E, obs, best, mask=mask)       # bool (N, 16)
share = dict(zip(dj.PARAM_NAMES, flags.mean(0)))
```

A flag is set where the derivative of a unit's loss with respect to a physical parameter is
exactly zero: a threshold upstream never switches over the record (no snow for `tsnow` and
`ddf`, an interflow limit that never binds for `fc`), so the data do not constrain that
parameter there. A derivative-free optimiser returns a value for it all the same.

## Snow-17

`CrestConfig(snow="snow17")` replaces the degree-day scheme (`tsnow`, `ddf`) by Snow-17
(Anderson, 2006) as coded in EF5's `Snow17Model.cpp`, with five calibrated parameters:
`scf` (gauge-catch correction of snowfall), `mfmax` and `mfmin` (seasonal melt factor),
`uadj` (wind function of rain-on-snow melt) and `pxtemp` (rain/snow temperature); `nmf`,
`tipm`, `mbase` and `plwhc` are fixed at 0.15, 0.1, 0 and 0.04. Three departures from the EF5
code: the rain/snow split is a logistic function of width 0.5 degC around `pxtemp`, so that
`pxtemp` receives a gradient; the seasonal melt-factor weight is Anderson's
`0.5 sin(2 pi (doy - 81) / 366) + 0.5`; and a ripening pack keeps `plwhc * deficit` of liquid
water in addition to its capacity before refreezing, so that the step conserves water.

```python
cfg = dj.CrestConfig(snow="snow17")
params = dj.default_parameters(N, area_km2, config=cfg, elev_m=elev)   # 19 parameters + area, elevation
doy = dj.day_of_year(dates)                                            # (T,) day of the year
Q = dj.simulate(P, T, E, params, cfg, doy=doy)
res = dj.calibrate(P, T, E, obs, area_km2, mask=mask, config=cfg, doy=doy, elev_m=elev)
```

`dj.parameter_names(cfg)` gives the parameter order, `dj.water_balance(..., doy=doy)` the
balance including the water added by `scf`, and saved files record the snow scheme, which
`config_from_meta` restores.

## Memory

`remat=True` (used by `calibrate`) recomputes every daily step in the backward pass and keeps
the gradient of 665 catchments over 4,383 days at about 0.3 GB. For batches of tens of
thousands of units, `remat=96` stores the states only every 96 steps and recomputes each
segment, which needs less memory at the cost of one more forward pass.

## Reproducibility

The random numbers are JAX's and depend only on `seed`. On a GPU, XLA autotuning may pick
different kernels in a new process, which changes float32 rounding and, over 2,048 Adam steps,
the parameter sets. With autotuning off a rerun reproduces the earlier run bit for bit, at the
same speed; every run of the paper used

    export XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0"

(append to `XLA_FLAGS` rather than replacing it). Within one process results always repeat
exactly.

## Differences from the PyTorch API

| | `dcrest` (PyTorch) | `dcrest.jax` |
|---|---|---|
| default bounds | package ranges; a released file carries its own | Table 2 of the paper, the ranges of the released sets |
| parameters | 16 (degree-day snow), optional tension-water extension | 16, or 19 with Snow-17 |
| `calibrate` | one start per call, user loss function | all starts in one batch, `nse_loss` |
| `nse_loss` | factory returning a function | `nse_loss(sim, obs, mask)` → `(loss, valid)` |
| `load_parameters` | tensors | NumPy arrays |

`examples/06_jax_quickstart.py` runs every step above on the bundled 8-catchment sample.
