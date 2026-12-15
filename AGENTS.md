# AGENTS.md — orientation for coding agents

Read this before touching the repository. It states what the code is, the five
rules that prevent silently-wrong results, and the shortest path to a working
run. Humans should read `README.md` instead; this file is terser and assumes you
will verify claims by running things.

## What this is

`dcrest` is the CREST rainfall–runoff model — the hydrologic core of the EF5
operational forecasting system — reimplemented so that discharge is
differentiable with respect to **both** the parameters and the meteorological
forcing. Two implementations of the same equations live here:

- `dcrest.jax` (release 1.1.0, the default): the whole time loop, its gradient
  and the optimiser update compile into one XLA program. The paper's results and
  the `v1.1` parameter sets come from this code. Docs: `docs/jax.md`.
- `dcrest` (PyTorch, release 1.0.0): unchanged API, optional dependency. The
  rules, examples 01–05 and most of this file describe it.

Do not let the two diverge: a change to the physics goes into both, and
`tests/test_jax_*.py` compares them where both libraries are installed.

Two consequences, and they are the reason the package exists:

1. Parameters can be fitted by gradient descent over thousands of catchments at
   once, instead of one catchment at a time by a derivative-free search.
2. The forcing sits on the same footing as the parameters, so the model can be
   **inverted**: frozen, and solved for the input that reproduces an observed
   hydrograph. That is what makes it usable as a decoder in forcing-inversion
   and data-assimilation problems.

The repository also ships **dCREST-CAMELS**: parameter sets for 665 CAMELS-US
catchments, calibrated and scored under the community benchmark protocol, in
`camels/`.

## Run something in 60 seconds

```bash
pip install -e ".[jax,test]"                 # JAX
pytest -q tests/test_jax_*.py                # 12 tests, ~1 min on a CPU
python examples/06_jax_quickstart.py

pip install -e ".[torch,test]"               # PyTorch (plain ".[test]" no longer installs torch)
python scripts/selfcheck.py     # 8 checks, ~20 s, non-zero exit if anything is broken
```

`selfcheck.py` is the fastest way to know a PyTorch checkout works. It runs the model, checks
that gradients reach the forcing and every parameter, loads the four release 1.0.0
parameter sets, and reproduces the published test NSE from the bundled sample.
Then:

```bash
python examples/02_camels_released_parameters.py    # real catchments, 8 s
pytest -q                                           # 53 tests, ~2 min
```

`examples/` is ordered; each file is standalone, prints what it did, and asserts
its own result where there is a number to check. Start at 01 and stop when you
have what you need.

| example | shows | runtime |
|---|---|---|
| `01_run_the_model.py` | shapes, the forward call | 4 s |
| `02_camels_released_parameters.py` | load a released set, reproduce its published skill | 8 s |
| `03_calibrate.py` | gradient-descent calibration of 8 catchments at once | ~2 min |
| `04_invert_the_forcing.py` | freeze the model, solve for precipitation | ~3 min |
| `05_gradient_health.py` | find parameters that receive no gradient | 17 s |
| `06_jax_quickstart.py` | the JAX API: simulate, released sets, calibrate, zero-gradient flags | ~1 min |

## The five rules

**1. Forcing is `(T, N)`, parameters are `(N,)`, discharge is `(T, N)`.**
`N` is the number of modelling units (catchments). Units never interact, so the
whole batch runs in parallel — calibrating 600 catchments costs little more than
calibrating one. Units are mm per step throughout, degC for temperature. A
`(T,)` array broadcast against `(T, N)` is rejected, not silently expanded.
So are NaN/inf anywhere in the forcing, negative precipitation or PET,
non-positive `area_km2`, and a non-positive `dt_hours` (`simulate(...,
validate=True)`, the default). Fill gaps with `numpy.nan_to_num` first. The
checks are a few reductions per call and do not measurably slow an optimisation
loop (measured: identical seconds per iteration with and without them);
`validate=False` skips them once the inputs have been checked.

**2. Load a released parameter set with its own config. Never a bare `CrestConfig()`.**

```python
params, meta = dcrest.load_parameters("camels/dCREST_CAMELS_v1.0_daymet665.npz")
cfg = dcrest.config_from_meta(meta)          # carries the UH clamp AND the bounds
Q = dcrest.simulate(P, T, E, params, cfg)
```

A set is only valid under the unit-hydrograph clamp and the parameter ranges it
was fitted under. `config_from_meta` reads both from the file. Constructing
`CrestConfig()` by hand gives different discharge, or a spurious out-of-bounds
error, with no warning.

**3. Spin up, then mask. Do not truncate.**
Start the simulation ~3 years before the window you score, and exclude the
warm-up with a boolean mask rather than by slicing the forcing. Initial states
are seeds, not calibrated quantities. `examples/_data.py` has `run_window()` and
`scoring_mask()` for exactly this.

**4. Check `gradient_activity()` after any change to bounds or structure.**
A parameter whose gradient is identically zero is not being calibrated, and no
loss curve will tell you. This is not hypothetical: in the first calibration of
this model two of sixteen parameters were inert (`fc` bounded so its cap never
bound; `kmult` clamped by the UH floor). A value near 1.0 means dead.

**5. `1 - NSE` and `1 - KGE` are the losses; both are differentiable.**
`dcrest.metrics` returns per-unit `(N,)` tensors. Take `.mean()` over units for
a scalar loss and `.median()` for the number you report — the CAMELS literature
reports medians across catchments.

## Layout

```
src/dcrest/
  jax/           the JAX implementation: model, kernels, routing, calibrate, sce, io, diagnostics
  model.py       CrestConfig, simulate(), CrestLumped   ← start here (PyTorch)
  params.py      bounds, defaults, raw↔physical transforms, gradient diagnostics
  metrics.py     NSE / KGE
  io.py          parameter sets: save/load with provenance
  kernels/       snow, canopy, soil (VIC curve + aquifer), reservoir
  routing/       Gamma unit hydrograph
camels/          released parameter sets (npz + csv), calibration seeds, metrics
examples/        numbered, runnable, self-checking
  data/          8-basin CAMELS sample so examples work offline
scripts/
  selfcheck.py         eight checks in ~20 s, non-zero exit on failure  ← run this
  verify.py            numerical identity vs a reference implementation
  gen_parameter_table.py  regenerates docs/parameters.md from the code
  calibrate_camels.py  full 665-catchment calibration driver
  select_camels.py     best-of-N selection and the SAC-SMA paired comparison
  fetch_camels.py      obtain the full 665-catchment forcing (not in git: 96 MB)
tests/           53 tests: physics, gradients, execution, regression
docs/
  model.md       the process chain, equation by equation
  parameters.md  all 16 parameters: meaning, units, ranges, what they trade off
  camels.md      how the released sets were produced and how they place
```

## Parameter sets in `camels/`

| file | basins | forcing | params | median test NSE |
|---|---|---|---|---|
| `dCREST_CAMELS_v1.1_daymet665` | 665 | Daymet | 16 | 0.661 |
| `dCREST_CAMELS_v1.1_maurer528` | 528 | Maurer | 16 | 0.661 |
| `dCREST_CAMELS_v1.0_daymet665` | 665 | Daymet | 16 | 0.662 |
| `dCREST_CAMELS_v1.0_maurer528` | 528 | Maurer | 16 | 0.659 |
| `dCREST_CAMELS_v1.0t_tension665` | 665 | Daymet | 17 | 0.669 |
| `dCREST_CAMELS_v2A_inversion_decoder` | 665 | Daymet | 16 | — (different protocol) |

**v1.1 is the default choice** (calibrated with `dcrest.jax`, the sets of the
paper; six runs each in `camels/members_v1.1/`). v1.0 holds the release 1.0.0
sets of the same model. Test window is 1989-10-01..1999-09-30, which the
calibration never touched.

**v2A is a trap in two ways.** It was calibrated 1983–2000 for a study needing a
frozen model over 2003–2014, so its calibration period *contains* the benchmark
test window — never score it there. And it predates the provenance format: its
metadata holds only `ids`, `bounds` and `uh_kmin_h`, so it has no stored metrics
and `config_from_meta` fills `dt_hours` and `uh_nstep` from defaults. A loop over
all sets that reads `meta["metric_test_nse"]` raises `KeyError` on v2A.

## Things that will bite you

- **Contended GPU (PyTorch).** The model is a long recursion over short steps, so it is
  kernel-launch bound, not compute bound: expect under 10% utilisation. Set
  `compile_step=True` for an ~8× speed-up on long runs, and run several jobs
  concurrently rather than trying to make one job saturate the card.
- **Memory in long back-propagation.** Every step of the recursion stores its
  intermediates. Set `checkpoint_every=96` for multi-decade daily runs;
  gradients are bit-identical, cost is one extra forward pass.
- **`sanitize=True` (default) hides pathological units** by replacing non-finite
  intermediates. That is deliberate — one bad unit would otherwise poison the
  whole batch's gradient — but set it `False` when you are debugging physics.
- **float32 vs float64.** The compiled and eager paths agree to ~1e-14 in
  float64 but differ by a few times 1e-6 in float32 after several hundred
  recursive steps, because fusion reassociates additions. Both are correct.
- **JAX GPU runs are not bitwise repeatable across processes.** XLA autotuning
  can pick different kernels, so the same seed gives slightly different
  calibrations in a new process. Set `XLA_FLAGS=--xla_gpu_autotune_level=0` when
  two runs must match; compare medians, not individual catchments.
- **NaN in observations is normal.** USGS discharge has gaps. Always pass a
  mask; the metrics take one.

## Verifying a change

```bash
python scripts/selfcheck.py  # first: self-contained, ~20 s, non-zero exit on failure
pytest -q                    # must stay green, ~2 min
python scripts/gen_parameter_table.py --check   # docs still match the code
python scripts/verify.py     # numerical identity: finite differences, water
                             # balance, checkpointing, CPU vs CUDA
```

For `dcrest.jax`: `pytest -q tests/test_jax_*.py`. `selfcheck.py` and `pytest`
are self-contained and are what CI runs.

`verify.py` goes further but **three of its rows need an external reference
implementation** that is not in this repository. Without it those rows print
`SKIPPED`; the remaining checks still run. The paper's data archive ships it in
`verification/study_root`, found automatically when the archive layout is kept;
otherwise point `DCREST_STUDY_ROOT` at a folder that has `crest_blackbox.py`, or
use `--require-reference` to make its absence an error.

Tolerances, not zeros. The internal checks that should be exactly zero are the
checkpointing and router equivalences; the reference comparisons agree to
float64 round-off (~1e-14) and, in float32, to ~2e-5 after 3000 recursive steps.
Read the table's own tolerance column rather than expecting 0.

## Scope

Lumped only: one modelling unit per tensor column, no lateral coupling, response
translated by a per-unit Gamma unit hydrograph. Cell-to-cell channel routing —
the *coupled routing* half of the full CREST — is **not** implemented. Snow is
degree-day, not Snow-17. The kernels are grid-independent and take `dt_hours`,
so distributed and sub-daily configurations are an addition rather than a
rewrite, but they do not exist today. Do not claim otherwise in documentation.
