# dcrest.jax equivalence report

Measured 2026-12-12 on branch `jax-1.1.0`. `dcrest.jax` repackages the JAX code the dCREST paper
was recomputed with (the *experiment*: `dcrest_jax.py`, `jr.py`, `adam_runs.py`, `sce_jax.py`,
`audit.py` and their `out/` files in `code/experiments/jax_repro_2026-12-11` of the paper
project). This report compares the package with that code and with its stored outputs.

Environment: jax 0.12.0 with the CUDA 12 plugin, NumPy 2.5.5, Python 3.12.2, one NVIDIA RTX 4500
Ada (24 GB). The card was shared with two unrelated jobs throughout, so wall-clock times below
are not benchmarks. The numbers come from three scripts: `scripts/jax_equivalence.py <check>
--experiment DIR` (checks `model32`, `model64`, `adam`, `sce`, `released`, `audit`, `jaxpr`),
`scripts/jax_equivalence_rerun.py` and `scripts/jax_equivalence_same_process.py`.

## Summary

| # | Check | Result |
|---|---|---|
| 1 | Model and gradient, package vs experiment, same process | **bitwise equal** on the GPU and on the CPU, float32 and float64 |
| 2 | `calibrate` vs `out/adam_P_daymet_all.npz` | **not bitwise**; max abs difference 0.054 in `best_loss`. The experiment's own script, rerun four times, gives four different results, one of which follows the stored history. In one process the two drivers are bitwise equal |
| 3 | `sce_ua` vs `out/sce_ngs8_seed0.npz` | **not bitwise**, same cause; in one process the two drivers are bitwise equal |
| 4 | Released v1.0 Daymet set through `dcrest.jax` | **pass**: median test NSE 0.6616, all 665 within 1e-4 of the stored values (max 3.7e-5) |
| 5 | `pytest tests/test_jax_*.py` | **12 passed, 1 skipped** (the PyTorch comparison; no environment here has both libraries) |

The cause of 2 and 3 lies below both code bases: on this GPU, separate processes compile the
same program to executables that differ in float32 rounding, and the optimisers amplify that.
The stored files are one such outcome. The variation was not seen with XLA's autotuning
switched off (`--xla_gpu_autotune_level=0`, two runs).

## 1. Model and gradient

Parameters: `out/selected_daymet.npz`; data: the Daymet training window (665 catchments, 4,383
days). Reference: `dcrest_jax.simulate(..., remat=True, unroll=8)` and the gradient of the
summed per-unit loss with respect to the 16 physical parameter vectors. Package:
`dcrest.jax.simulate(..., remat=True, unroll=8)` and `dcrest.jax.nse_loss`. Both are compiled in
the same process, with the forcing either passed as arguments of the compiled function (as the
calibration driver does) or closed over as constants (as the experiment's audit does).
`np.array_equal` in every cell:

| | GPU float32 | GPU float64 | CPU float32 | CPU float64 |
|---|---|---|---|---|
| discharge (4383 × 665), forcing as arguments | equal | equal | equal | equal |
| discharge, plain call `dcrest.jax.simulate(...)` | equal | equal | equal | equal |
| gradient (665 × 16), forcing as arguments | equal | equal | equal | equal |
| discharge, forcing closed over | equal | equal | equal | equal |
| gradient, forcing closed over | equal | equal | equal | equal |

The programs are the same before compilation as well (check `jaxpr`): the whole Adam step
(loss, gradient, best-iterate bookkeeping, update) traced from the experiment's functions and
from the package's functions, assembled as `calibrate` assembles them, is the same jaxpr text,
123,943 characters.

One property of the experiment's code that the package inherits: on the GPU the two calling
conventions do not give the same bits. Arguments against closure, reference alone: discharge
differs by up to 5.0e-5 mm d⁻¹ (float32) and 4.3e-14 (float64), the gradient by up to 1.5e-4 and
4.3e-14. On the CPU they are identical. Compare like with like.

## 2. Adam calibration

`dcrest.jax.calibrate(P, T, E, obs, area, mask=mask, n_starts=6, seed=20261211)` with the default
schedule, against `out/adam_P_daymet_all.npz`:

| quantity | shape | bitwise | max abs difference |
|---|---|---|---|
| `best_loss` | (6, 665) | no | 0.054 |
| `ph3_params` | (6, 665, 16) | no | 4937 (a `hmaxaq` in mm; different local optimum) |
| `hist` (median best loss per start) | (256, 7) | no | 0.0016 |
| share of exact zeros in the first gradient | (16,) | yes | 0 |

Median test NSE of the per-catchment selection: 0.6619 (this run) against 0.6613 (experiment);
`select_best` picks the same start as the experiment in 602 of 665 catchments. 351 s for 2,048
steps plus 56 s compilation on the shared card (experiment, free card: 165 s plus 48 s).

Why it is not exact. The experiment's own loop (`adam_runs.py`, copied verbatim into
`scripts/jax_equivalence_rerun.py` and stopped after 64 steps; `dcrest.jax` is not involved and
nothing is written to the experiment directory) was run in six separate processes and its first
eight history rows compared with the stored file:

| XLA flags | runs | reproduce the stored rows exactly | distinct results (all arrays compared) |
|---|---|---|---|
| default | 4 | 1 | 4 |
| `--xla_gpu_autotune_level=0` | 2 | 0 | 1, different from the four above |

The inputs of all six runs are identical, starting points included. After the first step two of
the default runs differ in the loss of 2,129 of the 3,990 units (by at most 3.8e-6) and in 37 %
of the gradient entries (median relative difference 3.7e-7); 64 Adam steps later their
parameters differ by up to 0.84 in the unconstrained variables. Within a process the same
executable returns the same bits on every call. With autotuning switched off the two runs agree
with one another, in a result that is not the stored one.

That the driver itself is the same was checked in one process
(`scripts/jax_equivalence_same_process.py DIR adam 256`), where the two compilations came out
alike: the experiment's loop with 256 steps (four phases of 64, three restarts) and
`dcrest.jax.calibrate(..., schedule=AdamSchedule(iterations=256))` give identical `best_loss`,
history, first gradient and parameters at all four phase ends (max abs difference 0). The
random keys are therefore used in the same order.

## 3. SCE-UA

`dcrest.jax.sce_ua(P, T, E, obs, area, mask=mask, n_complexes=8, max_evals=40000, seed=0)` against
`out/sce_ngs8_seed0.npz` and `.json`. Both stop after 100 shuffles; mean evaluations per
catchment 40,078 (stored: 40,109).

| quantity | shape | bitwise | identical | max abs difference |
|---|---|---|---|---|
| `final_params` | (665, 16) | no | 57 % of values | 5933 (a `hmaxaq` in mm) |
| `final_evals` | (665,) | no | 379 catchments | 11,205 |
| `final_train_nse` | (665,) | no | 379 catchments | 0.82 |
| `final_test_nse` | (665,) | no | 379 catchments | 39.7 (one catchment with strongly negative NSE) |
| history, mean evaluations | (101,) | no | first row | 45.3 |
| history, median best loss | (101,) | no | 3 rows | 0.0022 |

Median train NSE 0.7817 (stored 0.7801), median test NSE 0.6607 (stored 0.6604); 464 s on the
shared card (experiment, free card: 240 s). Every catchment runs its own search: 379 of them
are reproduced bit for bit, parameters and evaluation counts included, and the others take a
different path. An earlier run of the same call the same day needed 101 shuffles instead of 100
(its comparison was lost to an error in the reporting script, since corrected), so two runs of
the package do not agree with each other either.

In one process (`scripts/jax_equivalence_same_process.py DIR sce 3000`), the experiment's
functions (`fitness`, `cce`, `shuffle`, executed from `sce_jax.py`) under its loop and
`dcrest.jax.sce_ua`, both to 3,000 evaluations (7 shuffles): best parameters, best loss,
evaluation counts and history are identical (`np.array_equal`).

## 4. Released parameters

`dcrest.jax.load_parameters("dCREST_CAMELS_v1.0_daymet665.npz")`, `config_from_meta`, simulation
of the test window (1986-10-01 to 1999-09-30, scored from 1989-10-01), metrics as `jr.metrics`:

| | GPU | CPU |
|---|---|---|
| median test NSE (stored: 0.66162084) | 0.66162083 | 0.66162083 |
| max abs difference to `metric_test_nse` | 3.7e-5 | 3.8e-5 |
| catchments within 1e-4 | 665 of 665 | 665 of 665 |
| max abs difference to `metric_test_kge` | 1.9e-5 | 1.9e-5 |

The bounds stored in the file equal `dcrest.jax.BOUNDS`; `dcrest.jax.summary` returns the same
NSE as `jr.metrics`, bit for bit.

## 5. Tests

| environment | command | result |
|---|---|---|
| jax 0.12.0, CPU (`JAX_PLATFORMS=cpu`) | `pytest tests/test_jax_*.py` | 12 passed, 1 skipped, 45 s |
| jax 0.12.0, GPU (shared) | same | 12 passed, 1 skipped, 249 s |
| jax 0.4.30, CPU (scratch environment) | same | 12 passed, 1 skipped, 123 s |
| PyTorch 2.13 (no jax), CPU | `pytest` (whole suite) | 62 passed, 12 skipped, 280 s; on `main`: 62 passed, 9 skipped |
| PyTorch 2.13 | `scripts/selfcheck.py` | 8 of 8 |

The skipped JAX test compares discharge with the PyTorch model and needs both libraries in one
environment. The same comparison run across two environments (600 days, 5 units, float64,
parameters drawn inside the Table 2 bounds): max abs difference 2.8e-14 mm d⁻¹; float32:
5.7e-6. The three extra skips of the PyTorch run are the JAX test modules.

## Other checks

| check | result |
|---|---|
| water balance, 665 catchments, 13-year test run, float64 | max relative residual 1.3e-14 (experiment: 1.1e-14) |
| `zero_gradient_flags` vs `out/zero_gradient_flags.npy`, float64, GPU | all 10,640 flags equal; the same with the forcing closed over and with `unroll` 1 or 8 |
| the same on the CPU | 10,638 of 10,640 equal; the two others are `tsnow` and `ddf` of one catchment (11.28 % against 11.43 % of catchments) |
| automatic vs central finite differences (test suite, float64) | max relative error 2.3e-6 where the derivative is non-zero; the difference quotient is exactly 0 where the derivative is exactly 0 |

## Reproducing a stored run exactly

Not possible on demand with default XLA settings, for the experiment's script as for the
package. With `XLA_FLAGS=--xla_gpu_autotune_level=0` two runs agreed with each other; that is
the setting to try when runs have to be compared bit for bit. The two outcomes of the full
calibration differ by 0.0006 in median test NSE.
