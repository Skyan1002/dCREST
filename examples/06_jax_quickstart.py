"""06 — dcrest.jax: the same model in JAX, without PyTorch.

    python examples/06_jax_quickstart.py        # about 1 min on a CPU

Needs `jax` and `numpy` only. On the 8-catchment CAMELS sample it

1. loads the released dCREST-CAMELS v1.0 parameters and reproduces their stored test NSE,
2. closes the water balance from the recorded fluxes,
3. calibrates the 8 catchments from two starting points with a shortened Adam schedule,
4. lists the parameters whose derivative is exactly zero at the calibrated values.

Step 3 is a demonstration (256 steps, two starts); the released sets used the default schedule,
`dcrest.jax.calibrate(..., n_starts=10)`: 2,048 steps in four phases from ten starts.
"""
import os
import time

import numpy as np

import dcrest.jax as dj

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "data", "sample_camels.npz"), allow_pickle=True)
ids = [str(i) for i in z["ids"]]
dates = np.array([np.datetime64(str(d)[:10]) for d in z["dates"]])


def window(start, end, spinup_from):
    """Forcing and observations from `spinup_from` to `end`; the mask scores `start` onwards."""
    run = (dates >= np.datetime64(spinup_from)) & (dates <= np.datetime64(end))
    P, TA, PET = (np.asarray(z[k][run], np.float32) for k in ("P_daymet", "tmean", "pet"))
    return P, TA, PET, np.asarray(z["obs"][run], np.float32), dates[run] >= np.datetime64(start)


# The community benchmark windows, each with a three-year warm-up that is simulated, not scored.
train = window("1999-10-01", "2008-09-30", "1996-10-01")
test = window("1989-10-01", "1999-09-30", "1986-10-01")

# 1 -- released parameters: take the configuration from the file, never a bare CrestConfig()
params, meta = dj.load_parameters(
    os.path.join(HERE, "..", "camels", "dCREST_CAMELS_v1.0_daymet665.npz"), subset=ids)
cfg = dj.config_from_meta(meta)
P, TA, PET, obs, mask = test
Q = dj.simulate(P, TA, PET, params, cfg)
skill = dj.summary(Q, obs, mask)
print(f"{'gauge':>10} {'area km2':>9} {'NSE':>6} {'stored':>7} {'KGE':>6}")
for i, gid in enumerate(ids):
    print(f"{gid:>10} {params['area_km2'][i]:9.0f} {skill['nse'][i]:6.3f} "
          f"{meta['metric_test_nse'][i]:7.3f} {skill['kge'][i]:6.3f}")
err = np.abs(skill["nse"] - meta["metric_test_nse"]).max()
print(f"max |NSE - stored| = {err:.1e}")
assert err < 1e-3, "released metrics not reproduced"

# 2 -- water balance: P = evaporation + runoff + loss + storage change, from recorded fluxes
residual = dj.water_balance(P, TA, PET, params, cfg)
print(f"\nwater balance, largest relative residual (float32): {np.abs(residual).max():.1e}")
assert np.abs(residual).max() < 1e-4

# 3 -- calibration: all catchments and both starts in one batch
P, TA, PET, obs, mask = train
t0 = time.time()
res = dj.calibrate(P, TA, PET, obs, params["area_km2"], mask=mask, n_starts=2,
                   schedule=dj.AdamSchedule(iterations=256, phases=2), log_every=64)
best, start = dj.select_best(res)
print(f"\ncalibrated {len(ids)} catchments x 2 starts in {res.seconds:.0f} s "
      f"(+ {res.compile_seconds:.0f} s compilation)")
print("training loss (1 - NSE), per start:", np.round(np.median(res.loss, 1), 3),
      " selected:", round(float(np.median(res.loss.min(0))), 3))
Pt, TAt, PETt, obst, maskt = test
nse_new = dj.summary(dj.simulate(Pt, TAt, PETt, best), obst, maskt)["nse"]
print(f"test NSE, median: this short run {np.median(nse_new):.3f}, "
      f"released set {np.median(skill['nse']):.3f}")
assert np.median(res.loss.min(0)) < 0.35 and np.median(nse_new) > 0.5

# 4 -- parameters the data say nothing about: derivative of the loss exactly zero
flags = dj.zero_gradient_flags(P, TA, PET, obs, best, mask=mask)
dead = {k: int(flags[:, i].sum()) for i, k in enumerate(dj.PARAM_NAMES) if flags[:, i].any()}
print(f"\ncatchments (of {len(ids)}) with an exactly zero derivative, by parameter: {dead or 'none'}")
print(f"OK ({time.time() - t0:.0f} s for steps 3 and 4)")
