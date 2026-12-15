# dcrest

**dCREST v1.0** is a differentiable implementation of **CREST** (Coupled Routing and
Excess Storage), the hydrologic model behind the [EF5](https://github.com/HyDROSLab/EF5)
operational forecasting system, written in **JAX** — with **dCREST-CAMELS**,
calibrated parameter sets for 665 CAMELS-US catchments.

The whole simulation, its derivative and the optimiser update are compiled into
one program, so gradient-based calibration of hundreds of catchments takes
minutes: six Adam calibration runs of all 665 CAMELS-US catchments take
under four minutes on one workstation GPU, compilation included, and one run takes about an
hour on eight CPU cores. Because discharge is differentiable with respect to
the parameters (and the forcing), the objective, the forcing product or a model
component can be changed without new sensitivity code, and the model can be
coupled with neural networks.

```bash
pip install -e ".[jax,test]"      # from a checkout; for a GPU install jax[cuda12] first
pip install -e ".[torch]"         # optional: the PyTorch implementation of the same model
```

(Not yet on PyPI; install from a checkout.) Python ≥ 3.9 with JAX ≥ 0.4.30. No
compiled extensions, no Fortran, no model-specific file formats.
`import dcrest.jax` does not import PyTorch.

> Using an agent on this repository? Point it at [`AGENTS.md`](AGENTS.md) — it
> is the short version, with the rules that prevent silently-wrong results.

## Quick start

```python
import numpy as np, dcrest.jax as dj

params = dj.default_parameters(n_units=3, area_km2=[120., 800., 4300.])
rng = np.random.default_rng(0)
P = rng.gamma(0.3, 12.0, (365, 3)).astype("float32")   # precipitation, mm/day
T = np.full((365, 3), 10.0, "float32")                 # air temperature, degC
E = np.full((365, 3), 3.0, "float32")                  # potential ET, mm/day

Q = dj.simulate(P, T, E, params)                       # (365, 3) discharge, mm/day
```

Forcing is `(T, N)`, parameters are `(N,)`, discharge is `(T, N)`. `N` is the
number of modelling units — catchments here — and units never interact, so the
whole batch runs in parallel. `simulate` works inside `jax.jit`, `jax.grad` and
`jax.vmap`; pass `remat=True` for gradients through long series, or `remat=96`
to store the states only every 96 steps for very large batches.

### Real catchments, released parameters

```python
# subset= selects and orders the catchments to match your forcing columns
params, meta = dj.load_parameters("camels/dCREST_CAMELS_v1.0_daymet665.npz",
                                  subset=["01031500", "02361000"])
cfg = dj.config_from_meta(meta)        # carries the UH clamp, the bounds and the snow scheme
Q = dj.simulate(P, T, E, params, cfg)  # P, T, E are (T, 2) here
```

Parameter columns must line up with forcing columns: the file holds 665
catchments, so pass `subset=` unless your forcing has all 665 in the file's own
order. Always build the config from the file's metadata; a set is only valid
under the unit-hydrograph clamp and parameter ranges it was fitted under.

### Calibrating

```python
res = dj.calibrate(P, T, E, obs, area_km2, mask=train_days)  # six Adam starts, 2,048 steps each
best, start = dj.select_best(res)       # per catchment: the start with the best training NSE
dj.save_parameters("mine.npz", best, ids, config=dj.CrestConfig())
flags = dj.zero_gradient_flags(P, T, E, obs, best, mask=train_days)   # inert parameters
```

All starts and catchments run in one batch. `dj.sce_ua(...)` runs a batched
SCE-UA search (one per catchment) under the same loss and bounds, for comparing
optimisers.

### Snow-17

`dj.CrestConfig(snow="snow17")` replaces the two-parameter degree-day snow
scheme by Snow-17 as coded in EF5 (`Snow17Model.cpp`), with five calibrated
parameters (`scf`, `mfmax`, `mfmin`, `uadj`, `pxtemp`). The simulation then
needs the day of the year of every step and the mean elevation of every unit:

```python
cfg = dj.CrestConfig(snow="snow17")
params = dj.default_parameters(3, area_km2=[120., 800., 4300.], config=cfg, elev_m=[300., 900., 2100.])
Q = dj.simulate(P, T, E, params, cfg, doy=dj.day_of_year(dates))
```

`calibrate`, `sce_ua` and `zero_gradient_flags` take the same `doy`/`elev_m`
inputs. On CAMELS-US, Snow-17 fits the calibration period better but does not raise test skill (see the paper's Supplementary
Section S7); the released sets use the degree-day scheme, and the Snow-17
calibrations are in the Zenodo archive.

### Repeatable GPU runs

With XLA's autotuning of GPU kernels switched off, a calibration repeated with
the same seed reproduces the earlier run bit for bit; it does not change the
speed. All runs of the paper used it:

```bash
export XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0"
```

Details: [`docs/jax.md`](docs/jax.md). `examples/06_jax_quickstart.py` runs every
step on the bundled 8-catchment sample.

## Examples

Numbered, standalone, and each one checks its own result. Example 06 uses the
JAX API; 01–05 use the optional PyTorch API.

```bash
python examples/06_jax_quickstart.py                # simulate, released sets, calibrate, zero-gradient flags
python examples/01_run_the_model.py                 # shapes and the forward call (PyTorch)
python examples/02_camels_released_parameters.py    # reproduce published skill (PyTorch)
python examples/03_calibrate.py                     # gradient-descent calibration (PyTorch)
python examples/04_invert_the_forcing.py            # solve for precipitation (PyTorch)
python examples/05_gradient_health.py               # find inert parameters (PyTorch)
```

They run on an 8-catchment CAMELS sample shipped in `examples/data/` (1.1 MB),
so nothing needs downloading.

## dCREST-CAMELS parameter sets

In `camels/`, as `.npz` (with provenance) and `.csv` (one row per gauge); the
six runs behind each set are in `camels/members/`.

| file | catchments | forcing | params | median test NSE |
|---|---|---|---|---|
| `dCREST_CAMELS_v1.0_daymet665` | 665 | Daymet | 16 | 0.662 |
| `dCREST_CAMELS_v1.0_maurer528` | 528 | Maurer | 16 | 0.663 |

Calibrated with `dcrest.jax.calibrate` and scored under the community benchmark
protocol (Newman et al. 2017; Kratzert et al. 2019): train 1999-10-01 to
2008-09-30, **test 1989-10-01 to 1999-09-30**, six Adam runs, per catchment the
run with the best *training* NSE — the same best-of-N-on-calibration rule behind
the published SAC-SMA benchmark, so the numbers are directly comparable.

Test window 1989–1999, Maurer precipitation, the 528 shared catchments of the
531-catchment comparison set (Kratzert, 2019, HydroShare collection):

| model | median test NSE | paired ΔNSE (dCREST − model) |
|---|---|---|
| LSTM, regional (Kratzert et al. 2019) | 0.760 | −0.081 |
| HBV upper benchmark (mean of 100 calibrated runs) | 0.679 | −0.006 |
| dCREST, mean of the 6 Adam runs | 0.673 | – |
| mHM (489 catchments) | 0.665 | +0.000 |
| SAC-SMA + Snow-17, calibrated 1980–1995 (overlaps the test window) | 0.664 | −0.007 |
| **dCREST v1.0, best of 6 (this release)** | **0.663** | – |
| SAC-SMA + Snow-17, calibrated 1999–2008 (period-matched) | 0.608 | +0.039 |
| VIC | 0.554 | +0.079 |

See [`docs/camels.md`](docs/camels.md).

## The model

```
P, T_air  ── degree-day snow (tsnow, ddf) or Snow-17 ────► liquid input
          ── interception store (ft·wm, evaporates first) ► input to soil
          ── CREST soil column + aquifer ────────────────► overland
                VIC infiltration curve (wm, b, im)         interflow
                ET, then aquifer-supported residual ET     baseflow
                soil → aquifer drainage (ksoil)
                fill-and-spill aquifer (hmaxaq)
                exponential baseflow (gwc, gwe)
  overland ── linear reservoir (qc) ──► release
  (release + interflow + baseflow + spill) · (1 − lf)
          ── Gamma unit hydrograph (nshape, kmult) ───────► Q
```

Two features distinguish CREST from the HBV/GR family:

* **Runoff generation is a VIC variable-infiltration-capacity curve.** Storage
  capacity is distributed across the unit with shape exponent `b`, and runoff is
  saturation excess integrated over that distribution — not a pointwise power
  law.
* **Baseflow is exponential from a fill-and-spill aquifer** of finite capacity,
  `base = gwc · expm1(gwe · GW / hmaxaq)`, rather than a linear reservoir. It
  goes smoothly to zero as the aquifer empties, so a dry aquifer needs no dead
  threshold and the gradient survives everywhere.

[`docs/model.md`](docs/model.md) has the chain equation by equation;
[`docs/parameters.md`](docs/parameters.md) has every parameter with units,
ranges and what it trades off against.

## Correctness

The soil-runoff kernel agrees with a NumPy port of EF5's `CRESTModel.cpp`
(itself verified against the C++) to single-precision round-off. The water
balance closes to 9e-15 (relative, float64), also with Snow-17; automatic and
central finite-difference derivatives agree (median relative error 6e-7); and
the JAX and PyTorch implementations agree to 9e-13 mm/day in float64 for the
665 released catchments. `pytest tests/test_jax_*.py` runs the checks that need
no external data; the scripts behind every verification number of the paper are in
the Zenodo archive.

**Provenance.** The soil column (VIC infiltration curve, evaporation, interflow/
overland split) follows EF5's CREST water balance (`CRESTModel.cpp`). The aquifer
(ksoil drainage, fill-and-spill store, exponential baseflow, aquifer-supported ET)
follows CRESTPhys, a groundwater option in a development fork of EF5
(github.com/chrimerss/EF5, commit 780420d), which codes the CRESTv3.0 bucket (Chen
et al. 2023); unlike CRESTPhys, the excess capped by `fc` becomes interflow, as in
CREST, rather than aquifer recharge. Snow-17 follows EF5's `Snow17Model.cpp`
with three departures: a smooth rain/snow split (so that `pxtemp` receives a
gradient), Anderson's (2006) seasonal melt-factor term, and a ripening step that
conserves water. The interception store, fast reservoir, degree-day snow and unit
hydrograph have no counterpart in EF5's CREST.

## Performance

Daymet configuration, 665 catchments × 4,383 days, single precision, one
workstation (RTX 4500 Ada; eight cores of a Xeon E5-2687W v4):

| task | JAX (`dcrest.jax`) | PyTorch (`dcrest`) |
|---|---|---|
| forward simulation, GPU | 0.0126 s | 0.92 s |
| gradient (forward and backward pass), GPU | 0.054 s | 8.82 s |
| one Adam run of 2,048 steps, GPU | 109 s + 49 s compilation | — |
| six Adam runs side by side, GPU | 165 s + 46 s compilation | — |
| one Adam run of 2,048 steps, 8 CPU cores | 66 min + 5 s compilation | — |

The model is a long recursion over short steps. The PyTorch implementation calls
a compiled daily step from Python, so its time is set by the 4,383 calls and
barely changes with the batch; the JAX implementation compiles the whole time
loop (`lax.scan`) with its derivative, so the GPU stays busy and the time grows
with the batch only once the device is full.

## Dead parameters

A parameter whose gradient is identically zero is not being calibrated, and a
derivative-free optimiser cannot tell you — it just wastes a search dimension.
`dj.zero_gradient_flags(...)` reports, per parameter and unit, where the
derivative of the training loss is exactly zero. In the first calibration of this
model over 665 CAMELS catchments, two of sixteen parameters were inert: `fc`
bounded at (0, 150) mm/h, so the interflow cap never bound, and `kmult` clamped
by a 12-hour floor of the unit-hydrograph scale. Re-bounding `fc` to (0, 5) mm/h
and lowering the floor to 1 h activated both; the released sets use the
corrected settings.

## PyTorch implementation (optional)

`pip install -e ".[torch]"` adds the PyTorch implementation of the same model:
`import torch, dcrest`, then `dcrest.simulate`, `dcrest.load_parameters`,
`dcrest.config_from_meta` and `dcrest.CrestLumped`, whose unconstrained
parameters work with any `torch.optim` optimiser. It reads the same parameter
files (degree-day configuration) and agrees with the JAX implementation to
float64 round-off; it is slower for calibration (see Performance) but convenient
inside existing PyTorch code. `scripts/selfcheck.py` checks a PyTorch checkout in
about 20 s.

## Scope and limitations

* **Lumped only.** One modelling unit per array column, no lateral coupling;
  response is translated by a per-unit Gamma unit hydrograph. Cell-to-cell
  channel routing — the *coupled routing* half of the full model — is not
  implemented here.
* **Initial states are spin-up seeds**, not calibrated. Discard a warm-up period
  rather than tuning them. The released scores assume a three-year spin-up from
  the default states.
* **The interception store is an effective evaporating store.** Its capacity
  `ft · wm` is calibrated and supplies most of the evapotranspiration; it is not
  a leaf-interception capacity.

## Layout

```
src/dcrest/jax/   the JAX implementation (model, kernels, routing, calibrate, sce, io, diagnostics)
src/dcrest/       the optional PyTorch implementation
camels/           released parameter sets and the individual calibration runs
examples/         numbered, runnable, self-checking; 8-catchment sample included
scripts/          selfcheck.py, verify.py, gen_parameter_table.py, the PyTorch CAMELS pipeline
tests/            physics, gradients, execution, regression (test_jax_* for JAX)
docs/             jax.md, model.md, parameters.md, camels.md
AGENTS.md         orientation for coding agents
```

## Citation

Model, benchmark and parameter sets: Yan, S., Li, Z., Gourley, J.J., Chen, M.,
Zhu, S., Tang, G., Yong, B., Qian, W., Wen, Y., Saharia, M., Yang, T., Du, S.,
Hong, Y.,
*dCREST v1.0: A differentiable lumped CREST model for rapid calibration and
large-sample hydrological modelling* (manuscript submitted to Environmental
Modelling & Software). Code, parameter sets and calibration archive:
https://doi.org/10.5281/zenodo.25227985. Model lineage: Wang et al. (2011), CREST;
Chen et al. (2023), the CRESTv3.0 groundwater bucket; EF5 (Flamig et al., 2020;
HyDROS Lab / NOAA National Weather Service).

## Licence

MIT. Forcing and discharge in `examples/data/` are derived from public datasets
(CAMELS, Newman et al. 2015; IMERG V07, NASA GES DISC; USGS NWIS) and remain
subject to their providers' terms.
