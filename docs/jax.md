# dcrest.jax

The dCREST model, its calibration drivers and its checks in JAX. Same equations as the PyTorch
API ([model.md](model.md)); needs `jax` and `numpy` only. This is the code the dCREST paper was
recomputed with: [jax_equivalence_report.md](jax_equivalence_report.md) shows that it returns
the same bits as that experiment.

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
params, meta = dj.load_parameters("camels/dCREST_CAMELS_v1.1_daymet665.npz")
cfg = dj.config_from_meta(meta)                          # not a bare CrestConfig()
Q = dj.simulate(P, T, E, params, cfg)                    # forcing (T, 665) of the same catchments
skill = dj.summary(Q, obs, mask)                         # nse, kge, r, alpha, beta, n per unit
```

`load_parameters(path, subset=ids)` selects and orders catchments by gauge id. Start the
simulation three years before the scoring window and exclude the warm-up with `mask`. The files
`dCREST_CAMELS_v1.1_*` were calibrated with this code; the release 1.0.0 files
(`dCREST_CAMELS_v1.0_*`) load the same way, and `save_parameters` writes the same layout.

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
units run in one batch: 6 × 665 catchments over 4,383 days take 165 s on one free RTX 4500
Ada, plus 48 s of compilation; one run takes about an hour on eight CPU cores. `res.params` is `(starts, N, 16)`, `res.loss` the best training loss `(starts, N)`,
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

## Reproducibility

The random numbers are JAX's and depend only on `seed`. On a GPU, however, two processes can
compile the same program to executables that differ in float32 rounding, and 2,048 Adam steps
turn that into different (equally good) parameter sets; two runs agreed bit for bit with
`XLA_FLAGS=--xla_gpu_autotune_level=0`. Within one process results repeat exactly. See
[jax_equivalence_report.md](jax_equivalence_report.md).

## Differences from the PyTorch API

| | `dcrest` (PyTorch) | `dcrest.jax` |
|---|---|---|
| default bounds | package ranges; a released file carries its own | Table 2 of the paper, the ranges of the released sets |
| parameters | 16, optional tension-water extension | 16 |
| `calibrate` | one start per call, user loss function | all starts in one batch, `nse_loss` |
| `nse_loss` | factory returning a function | `nse_loss(sim, obs, mask)` → `(loss, valid)` |
| `load_parameters` | tensors | NumPy arrays |

`examples/06_jax_quickstart.py` runs every step above on the bundled 8-catchment sample.
