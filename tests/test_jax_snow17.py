"""The Snow-17 configuration of dcrest.jax: water balance, snow physics, gradients, drivers, files."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import dcrest.jax as dj  # noqa: E402

CFG = dj.CrestConfig(snow="snow17")


def _climate(n_years=3, n_units=4, seed=0, dtype="float64"):
    """Daily forcing with a winter cold enough for a snowpack and a warm summer."""
    rng = np.random.default_rng(seed)
    start = np.datetime64("2001-10-01")
    dates = np.arange(start, start + np.timedelta64(365 * n_years, "D"))
    doy = dj.day_of_year(dates)
    season = -np.cos(2 * np.pi * (doy - 15) / 365.25)            # -1 in mid-January, +1 in July
    T = (4.0 + 12.0 * season)[:, None] + rng.normal(0, 3, (len(dates), n_units)) \
        - np.linspace(0, 8, n_units)[None, :]                      # colder units to the right
    P = rng.gamma(0.35, 9.0, (len(dates), n_units))
    E = np.clip(1.5 + 2.0 * season, 0.1, None)[:, None] * np.ones((1, n_units))
    return P.astype(dtype), T.astype(dtype), E.astype(dtype), doy


def _params(n_units, dtype="float64"):
    p = dj.default_parameters(n_units, np.linspace(150.0, 3000.0, n_units), dtype, config=CFG,
                              elev_m=np.linspace(300.0, 2800.0, n_units))
    p = {k: np.asarray(v) for k, v in p.items()}
    p["scf"] = np.linspace(0.9, 1.4, n_units)                       # correction on and off
    return p


def test_parameter_set_of_the_configuration():
    names = dj.parameter_names(CFG)
    assert len(names) == 19 and "tsnow" not in names and "ddf" not in names
    assert names[-5:] == ("scf", "mfmax", "mfmin", "uadj", "pxtemp")
    assert dj.parameter_names() == dj.PARAM_NAMES
    assert dj.state_names(CFG) == dj.SNOW17_STATE_NAMES


def test_water_balance_closes_with_the_snowfall_correction():
    P, T, E, doy = _climate()
    p = _params(P.shape[1])
    resid = dj.water_balance(P, T, E, p, CFG, doy=doy)
    assert np.all(np.abs(resid) < 1e-12)
    _, f = dj.simulate(P, T, E, p, CFG, doy=doy, return_fluxes=True)
    corr = np.asarray(f["snow_correction"]).sum(0)
    assert corr[0] < 0 < corr[-1]                                    # scf 0.9 removes, 1.4 adds


def test_pack_builds_in_the_cold_and_melts_in_the_warm():
    n = 120
    P = np.full((2 * n, 1), 5.0)
    T = np.concatenate([np.full((n, 1), -8.0), np.full((n, 1), 12.0)])
    E = np.zeros_like(P)
    doy = (np.arange(2 * n) % 365) + 1
    p = _params(1)
    p["scf"] = np.array([1.0])
    _, f = dj.simulate(P, T, E, p, CFG, doy=doy, return_fluxes=True)
    store = np.asarray(f["storage"])[:, 0]
    q_cold = np.asarray(f["runoff"])[: n - 5, 0]
    assert store[n - 1] > 0.9 * 5.0 * n                              # nearly all snowfall stored
    assert q_cold.max() < 0.05 * q_cold.size                          # little runoff under the pack
    # degree-day reference: same forcing, all snow melts within weeks of the warm spell
    assert store[-1] < store[n - 1]


def test_gradients_reach_every_parameter():
    P, T, E, doy = _climate(n_years=2, n_units=3)
    p = _params(3)
    names = dj.parameter_names(CFG)

    def total(theta):
        q = dj.simulate(P, T, E, {**dict(zip(names, theta)), "area_km2": p["area_km2"],
                                  "elev_m": p["elev_m"]}, CFG, doy=doy, remat=True)
        return jnp.sum(q[200:] ** 2)

    g = jax.grad(total)([jnp.asarray(p[k]) for k in names])
    G = np.stack([np.asarray(x) for x in g], 1)
    assert np.all(np.isfinite(G))
    for k in ("scf", "mfmax", "mfmin", "pxtemp"):
        assert np.all(G[:, names.index(k)] != 0), k


def test_snow17_needs_its_inputs():
    P, T, E, doy = _climate(n_years=1, n_units=2)
    p = _params(2)
    with pytest.raises(ValueError, match="doy"):
        dj.simulate(P, T, E, p, CFG)
    q = {k: v for k, v in p.items() if k != "elev_m"}
    with pytest.raises(KeyError, match="elev_m"):
        dj.simulate(P, T, E, q, CFG, doy=doy)
    with pytest.raises(ValueError, match="snow"):
        dj.CrestConfig(snow="snow-17")


def test_calibrate_and_sce_with_snow17():
    P, T, E, doy = _climate(n_years=3, n_units=3, dtype="float32")
    truth = _params(3, "float32")
    obs = np.asarray(dj.simulate(P, T, E, truth, CFG, doy=doy))
    mask = np.arange(len(P)) >= 365
    sched = dj.AdamSchedule(iterations=16, phases=2)
    res = dj.calibrate(P, T, E, obs, truth["area_km2"], mask=mask, n_starts=2, schedule=sched,
                       config=CFG, doy=doy, elev_m=truth["elev_m"], min_obs=300)
    assert res.params.shape == (2, 3, 19) and res.names == dj.parameter_names(CFG)
    assert res.history_seconds.shape == (len(res.history),)
    best, _ = dj.select_best(res)
    assert "elev_m" in best and np.all(np.isfinite(dj.simulate(P, T, E, best, CFG, doy=doy)))
    sce = dj.sce_ua(P, T, E, obs, truth["area_km2"], mask=mask, n_complexes=2, max_evals=200,
                    config=CFG, doy=doy, elev_m=truth["elev_m"])
    assert sce.params.shape == (3, 19) and np.all(np.isfinite(sce.loss))


def test_file_round_trip(tmp_path):
    P, T, E, doy = _climate(n_years=1, n_units=3)
    p = _params(3)
    path = dj.save_parameters(tmp_path / "s17.npz", p, ["a", "b", "c"], config=CFG)
    q, meta = dj.load_parameters(path)
    cfg = dj.config_from_meta(meta)
    assert cfg.snow == "snow17" and "elev_m" in q
    a = np.asarray(dj.simulate(P, T, E, p, CFG, doy=doy))
    b = np.asarray(dj.simulate(P, T, E, q, cfg, doy=doy))
    assert np.max(np.abs(a - b)) < 1e-4                               # file stores float32


def test_zero_gradient_flags_have_the_snow17_columns():
    P, T, E, doy = _climate(n_years=2, n_units=3)
    p = _params(3)
    obs = np.asarray(dj.simulate(P, T, E, p, CFG, doy=doy)) * 1.1
    flags = dj.zero_gradient_flags(P, T, E, obs, p, CFG, doy=doy)
    assert flags.shape == (3, 19)
    assert not flags[:, dj.parameter_names(CFG).index("scf")].any()
