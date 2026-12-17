# dCREST-CAMELS

Calibrated parameter sets of dCREST v1.0 for the CAMELS-US catchments, produced
under the community benchmark protocol so the numbers sit directly beside
published CAMELS model comparisons.

## Protocol

Newman et al. (2017) and Kratzert et al. (2019):

* train `1999-10-01 .. 2008-09-30`, spin-up from `1996-10-01`
* **test `1989-10-01 .. 1999-09-30`**, spin-up from `1986-10-01`, never touched
  during calibration or run selection
* 665 catchments with Daymet forcing; with Maurer precipitation, the 528
  catchments shared with the 531-catchment comparison subset
* loss `1 − NSE` per catchment with the observed variance floored at
  0.1 mm² d⁻²; catchments with fewer than 730 observed training days are not fitted

Ten Adam runs per configuration with `dcrest.jax.calibrate` and its default
schedule (2,048 steps in four restart phases, per-catchment best-iterate
tracking, seed 20261211), all side by side in one batch on one GPU, with XLA
autotuning off so that a rerun reproduces the files bit for bit. The released
set takes, per catchment, the run with the best **training** NSE — the same
best-of-N-on-calibration rule behind the published SAC-SMA benchmark.

## The sets

| file | catchments | forcing | params | median test NSE |
|---|---|---|---|---|
| `dCREST_CAMELS_v1.0_daymet665` | 665 | Daymet | 16 | 0.661 |
| `dCREST_CAMELS_v1.0_maurer528` | 528 | Maurer | 16 | 0.661 |

`members/` holds each of the ten runs behind each set (`..._run0` starts from the
default values, runs 1–9 from perturbed starts). Each `.npz` stores the
parameters, `area_km2`, the bounds, the unit-hydrograph settings, the snow scheme,
per-catchment metrics (`metric_train_nse`, `metric_test_nse`, `metric_test_kge`,
`metric_selected_run`) and provenance (`prov_*`); the `.csv` has one row per gauge.

```python
import dcrest.jax as dj
params, meta = dj.load_parameters("camels/dCREST_CAMELS_v1.0_daymet665.npz", subset=ids)
Q = dj.simulate(P, T, E, params, dj.config_from_meta(meta))
```

## Where it places

Test window 1989–1999, Maurer precipitation, 528 shared catchments; ΔNSE is the
median over catchments of dCREST minus the published score of the reference:

| model | median test NSE | paired ΔNSE (dCREST − model) |
|---|---|---|
| LSTM, regional (Kratzert et al. 2019) | 0.760 | −0.078 |
| HBV upper benchmark (mean of 100 calibrated runs) | 0.679 | −0.004 |
| dCREST, mean of the 10 Adam runs | 0.673 | – |
| mHM (489 catchments) | 0.665 | +0.000 |
| SAC-SMA + Snow-17, calibrated 1980–1995 (overlaps the test window) | 0.664 | −0.005 |
| **dCREST v1.0, selected run of 10 (this release)** | **0.661** | – |
| SAC-SMA + Snow-17, calibrated 1999–2008 (period-matched) | 0.608 | +0.041 |
| VIC | 0.554 | +0.086 |

The SAC-SMA set calibrated on 1980–1995 has six of the ten test years in its
calibration period and is context only. The HBV upper benchmark is the mean of
100 calibrated runs; scored the same way, the mean of the ten dCREST runs reaches
a median NSE of 0.673 (paired +0.006 against HBV on common days).

## Reproducing

The calibration, selection and scoring scripts, the forcing archive and every
result file of the paper are in the Zenodo archive
(https://doi.org/10.5281/zenodo.25313972). With the forcing in place, one set
takes about four minutes on an RTX 4500 Ada:

```bash
export XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_level=0"
python code/runs/run_adam.py P_daymet all
```
