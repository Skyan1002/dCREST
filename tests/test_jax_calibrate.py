"""dcrest.jax: the Adam driver, SCE-UA and the zero-gradient check on small synthetic twins."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import dcrest.jax as dj  # noqa: E402
from _jax_data import forcing, random_parameters  # noqa: E402


@pytest.fixture(scope="module")
def twin():
    """Four units, 900 days of float32 forcing, observations simulated from known parameters.

    The last unit keeps 180 observed days in the loss window, fewer than ``min_obs``.
    """
    P, TA, PET, area = forcing(T=900, N=4, dtype=np.float32)
    truth = random_parameters(dj.BOUNDS, 4, area, seed=4, dtype=np.float32, spread=(0.3, 0.6))
    obs = np.array(dj.simulate(P, TA, PET, truth))
    obs[200, 1] = np.nan                                      # a gap in the record
    obs[300:, 3] = np.nan
    mask = np.arange(900) >= 120                              # warm-up excluded from the loss
    return P, TA, PET, obs, area, mask


def test_calibrate_recovers_a_low_loss_on_a_twin(twin):
    P, TA, PET, obs, area, mask = twin
    sched = dj.AdamSchedule(iterations=200, phases=2, lr=(0.05, 0.03), jitter=(0.0, 0.3))
    res = dj.calibrate(P, TA, PET, obs, area, mask=mask, n_starts=2, schedule=sched, seed=1)
    assert res.params.shape == (2, 4, 16) and res.loss.shape == (2, 4)
    assert res.phase_params.shape == (2, 2, 4, 16) and res.grad0.shape == (2, 4, 16)
    assert np.array_equal(res.phase_params[-1], res.params)
    assert res.history.shape[1] == 3 and res.history[-1, 0] == 200
    assert (np.diff(res.history[:, 1:], axis=0) <= 0).all()   # the best loss never gets worse
    assert res.seconds > 0 and res.compile_seconds > 0 and len(res.phase_seconds) == 2
    for i, (lo, hi) in enumerate(dj.BOUNDS.values()):
        assert (res.params[..., i] >= lo).all() and (res.params[..., i] <= hi).all()
    # a unit with too few observations is neither fitted nor scored
    assert np.isinf(res.loss[:, 3]).all() and (res.grad0[:, 3] == 0).all()
    assert np.isfinite(res.grad0).all() and (res.grad0[:, :3] != 0).any(-1).all()
    best, start = dj.select_best(res)
    assert np.array_equal(start, np.argmin(res.loss, 0)) and best["area_km2"].shape == (4,)
    # the starting values score 0.7 to 2.1 on this twin
    assert res.loss.min(0)[:3].max() < 0.05
    # the stored parameters are the scored iterate: simulating them gives the stored loss back
    loss, valid = dj.nse_loss(dj.simulate(P, TA, PET, best), obs, mask)
    assert np.array_equal(valid, [True, True, True, False])
    np.testing.assert_allclose(loss[:3], res.loss.min(0)[:3], rtol=2e-3, atol=2e-5)


def test_sce_ua_reduces_the_loss(twin):
    P, TA, PET, obs, area, mask = twin
    res = dj.sce_ua(P, TA, PET, obs, area, mask=mask, n_complexes=2, max_evals=700, seed=0)
    assert res.params.shape == (4, 16) and res.loss.shape == (4,) and res.evals.shape == (4,)
    assert res.evals.mean() >= 700 and res.history[0, 0] == 66      # the initial population
    assert (np.diff(res.history[:, 2]) <= 0).all() and res.history[-1, 2] < 0.5 * res.history[0, 2]
    for i, (lo, hi) in enumerate(dj.BOUNDS.values()):
        assert (res.params[:, i] >= lo).all() and (res.params[:, i] <= hi).all()
    p = dj.params.unstack(res.params.astype(np.float32), area)
    loss = dj.nse_loss(dj.simulate(P, TA, PET, p), obs, mask)[0]
    np.testing.assert_allclose(loss, res.loss, rtol=2e-3, atol=2e-5)


def test_zero_gradient_flags_find_the_snow_parameters_of_a_warm_climate():
    P, TA, PET, area = forcing(T=500, N=4, tmean=24.0)        # never below the snow threshold
    assert TA.min() > dj.BOUNDS["tsnow"][1]
    params = random_parameters(dj.BOUNDS, 4, area, seed=8, spread=(0.3, 0.7))
    obs = np.asarray(dj.simulate(P, TA, PET, random_parameters(dj.BOUNDS, 4, area, seed=9)))
    flags = dj.zero_gradient_flags(P, TA, PET, obs, params)
    assert flags.shape == (4, 16) and flags.dtype == bool
    names = dj.PARAM_NAMES
    # snowfall never happens, so the threshold has no effect; melt is limited by an empty pack,
    # so neither has the melt factor
    assert flags[:, names.index("tsnow")].all() and flags[:, names.index("ddf")].all()
    for k in ("wm", "ke", "ksoil", "gwc", "lf", "nshape", "kmult"):
        assert not flags[:, names.index(k)].any(), k


def test_nse_loss_is_one_minus_nse_above_the_variance_floor(twin):
    P, TA, PET, obs, area, mask = twin
    sim = dj.simulate(P, TA, PET, dj.default_parameters(4, area, dtype=np.float32))
    loss, valid = dj.nse_loss(sim, obs, mask, var_floor=0.0)
    np.testing.assert_allclose(1.0 - np.asarray(loss), dj.nse(sim, obs, mask), rtol=1e-5, atol=1e-6)
    s = dj.summary(sim, obs, mask, min_obs=100)
    np.testing.assert_allclose(s["nse"], dj.nse(sim, obs, mask), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(s["kge"], dj.kge(sim, obs, mask), rtol=1e-3, atol=1e-4)
    assert np.array_equal(valid, [True, True, True, False]) and (s["n"] == [780, 779, 780, 180]).all()
    assert np.array_equal(np.isnan(dj.summary(sim, obs, mask)["nse"]), [False, False, False, True])
