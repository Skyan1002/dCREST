"""dcrest.jax: the forward model, its water balance and its derivatives."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import dcrest.jax as dj  # noqa: E402
from _jax_data import forcing, random_parameters  # noqa: E402


def test_water_balance_closes_in_double_precision():
    P, TA, PET, area = forcing(T=1100, N=6)
    params = random_parameters(dj.BOUNDS, 6, area)
    q, f = dj.simulate(P, TA, PET, params, return_fluxes=True)
    step = f["precip"] - (f["et_canopy"] + f["et_soil"] + f["runoff"] + f["loss"] + f["storage_change"])
    assert float(jnp.max(jnp.abs(step))) < 1e-9                      # every step, in mm
    assert np.max(np.abs(dj.water_balance(P, TA, PET, params))) < 1e-10
    assert all(float(f[k].min()) >= 0 for k in ("et_canopy", "et_soil", "runoff", "loss", "storage"))
    assert all(float(f[k].sum(0).min()) > 0 for k in ("et_canopy", "et_soil", "runoff", "loss"))
    # the unit hydrograph only delays: discharge is the routed runoff, and the fluxes do not change it
    w = dj.gamma_uh(params["nshape"], dj.geomorphic_lag_hours(params["area_km2"]) * params["kmult"])
    np.testing.assert_allclose(q, jax.jit(dj.convolve_uh)(f["runoff"], w), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(q, dj.simulate(P, TA, PET, params), rtol=1e-12, atol=1e-14)


def test_batch_equals_per_unit_simulations():
    P, TA, PET, area = forcing(T=500, N=5)
    params = random_parameters(dj.BOUNDS, 5, area)
    batch = np.asarray(dj.simulate(P, TA, PET, params))
    assert batch.shape == (500, 5) and np.isfinite(batch).all() and (batch >= 0).all()
    for i in range(5):
        one = dj.simulate(P[:, i:i + 1], TA[:, i:i + 1], PET[:, i:i + 1],
                          {k: v[i:i + 1] for k, v in params.items()})
        np.testing.assert_allclose(batch[:, i], np.asarray(one)[:, 0], rtol=1e-10, atol=1e-12)


def test_autodiff_matches_central_finite_differences():
    N = 4
    P, TA, PET, area = forcing(T=400, N=N, seed=3)
    truth = random_parameters(dj.BOUNDS, N, area, seed=1, spread=(0.3, 0.7))
    obs = dj.simulate(P, TA, PET, truth)
    lo = np.array([dj.BOUNDS[k][0] for k in dj.PARAM_NAMES])
    hi = np.array([dj.BOUNDS[k][1] for k in dj.PARAM_NAMES])
    theta = dj.params.stack(random_parameters(dj.BOUNDS, N, area, seed=2, spread=(0.25, 0.75)))

    def loss(th):                                             # (N, 16) -> (N,)
        p = dict(zip(dj.PARAM_NAMES, th.T), area_km2=area)
        return dj.nse_loss(dj.simulate(P, TA, PET, p, remat=True), obs, min_obs=1)[0]

    grad = np.asarray(jax.jit(jax.grad(lambda th: loss(th).sum()))(theta))
    f = jax.jit(loss)
    rel = np.full((N, 16), np.nan)
    for i in range(16):
        h = np.zeros(16)
        h[i] = 1e-6 * (hi[i] - lo[i])
        fd = (np.asarray(f(theta + h)) - np.asarray(f(theta - h))) / (2 * h[i])
        rel[:, i] = np.abs(fd - grad[:, i]) / np.maximum(np.abs(grad[:, i]), 1e-12)
    live = grad != 0
    assert np.isfinite(grad).all() and live.mean() > 0.9
    assert np.median(rel[live]) < 1e-7 and rel[live].max() < 1e-4
    # an exactly zero derivative is an exactly flat loss (here: the interflow limit never binds)
    assert (rel[~live] == 0).all() and not live[:, dj.PARAM_NAMES.index("fc")].any()


def test_unit_hydrograph_weights_sum_to_one():
    n = jnp.asarray([0.3, 1.0, 2.0, 4.5, 8.0, 20.0])
    k = jnp.asarray([0.2, 5.0, 24.0, 60.0, 150.0, 400.0])
    w = np.asarray(dj.gamma_uh(n, k, nstep=30, dt_hours=24.0, kmin_h=1.0))
    assert w.shape == (30, 6) and (w >= 0).all()
    np.testing.assert_allclose(w.sum(0), 1.0, rtol=1e-12)
    impulse = np.zeros((40, 6))
    impulse[3] = 2.0
    out = np.asarray(jax.jit(dj.convolve_uh)(jnp.asarray(impulse), jnp.asarray(w)))
    np.testing.assert_allclose(out[3:33], 2.0 * w, rtol=1e-12)
    assert not out[:3].any() and not out[33:].any()
    np.testing.assert_allclose(dj.geomorphic_lag_hours(jnp.asarray([0.5, 1000.0])),
                               [0.35 * 24 * 1e-3 ** 0.38, 0.35 * 24], rtol=1e-12)


def test_raw_physical_round_trip():
    params = random_parameters(dj.BOUNDS, 7, np.ones(7), spread=(0.001, 0.999))
    back = dj.to_physical(dj.to_raw(params))
    assert set(back) == set(dj.PARAM_NAMES)                   # area_km2 is not a calibrated value
    for k in dj.PARAM_NAMES:
        np.testing.assert_allclose(back[k], params[k], rtol=1e-9)
    raw = {k: jnp.asarray([-40.0, 0.0, 40.0]) for k in dj.PARAM_NAMES}
    phys = dj.to_physical(raw)
    for k, (lo, hi) in dj.BOUNDS.items():
        np.testing.assert_allclose(phys[k], [lo, 0.5 * (lo + hi), hi], rtol=1e-12, atol=1e-12)
    start = dj.to_physical({k: jnp.asarray(v) for k, v in dj.params.default_raw(2).items()})
    for k in dj.PARAM_NAMES:
        np.testing.assert_allclose(start[k], dj.DEFAULTS[k], rtol=1e-5)
    p = dj.default_parameters(3, [10.0, 20.0, 30.0])
    assert all(p[k].shape == (3,) for k in dj.PARAM_NAMES + ("area_km2",))


def test_discharge_agrees_with_the_pytorch_model():
    torch = pytest.importorskip("torch")
    import dcrest
    N = 5
    P, TA, PET, area = forcing(T=600, N=N)
    cfg_t = dcrest.CrestConfig(bounds=dj.BOUNDS, uh_method="loop")
    params = random_parameters(dj.BOUNDS, N, area)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)          # noqa: E731
    q_torch = dcrest.simulate(t(P), t(TA), t(PET), {k: t(v) for k, v in params.items()}, cfg_t)
    q_jax = dj.simulate(P, TA, PET, params)
    np.testing.assert_allclose(np.asarray(q_jax), q_torch.numpy(), rtol=1e-9, atol=1e-11)


def test_segmented_remat_gives_the_same_gradient():
    """remat=k (states every k steps) matches per-step remat, also when k does not divide T."""
    import numpy as np
    import jax
    import jax.numpy as jnp
    import dcrest.jax as dj
    rng = np.random.default_rng(3)
    T, N = 101, 4
    P = rng.gamma(0.4, 8.0, (T, N)); TA = rng.normal(5, 8, (T, N)); E = np.full((T, N), 2.0)
    base = dj.default_parameters(N, [100.0, 500.0, 900.0, 2000.0])

    def total(wm, remat):
        q = dj.simulate(P, TA, E, {**base, "wm": wm}, remat=remat)
        return jnp.sum(q ** 2)

    wm = jnp.full((N,), 180.0)
    g1 = jax.grad(total)(wm, True)
    for k in (10, 25, 101):
        gk = jax.grad(total)(wm, k)
        assert np.allclose(np.asarray(gk), np.asarray(g1), rtol=1e-10, atol=0)
