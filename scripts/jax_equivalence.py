#!/usr/bin/env python3
"""Equivalence of ``dcrest.jax`` with the JAX code the dCREST paper was recomputed with.

Needs the experiment directory (``dcrest_jax.py``, ``jr.py`` and its ``out/`` files) and the
CAMELS forcing it reads; neither ships with this repository. Each check prints one JSON line;
``docs/jax_equivalence_report.md`` is written from those lines.

    python scripts/jax_equivalence.py model32  --experiment DIR   # model and gradient, float32
    python scripts/jax_equivalence.py model64  --experiment DIR   # the same in float64
    python scripts/jax_equivalence.py adam     --experiment DIR   # calibrate vs adam_P_daymet_all.npz
    python scripts/jax_equivalence.py sce      --experiment DIR   # sce_ua vs sce_ngs8_seed0.npz
    python scripts/jax_equivalence.py released --experiment DIR --params FILE.npz
    python scripts/jax_equivalence.py audit    --experiment DIR   # diagnostics vs audit.json (float64)
    python scripts/jax_equivalence.py jaxpr    --experiment DIR   # the Adam step as a program, before XLA

On a GPU, separate processes can compile the same program to executables that differ in rounding
(see the report), so ``adam`` and ``sce`` need not match the stored files bit for bit. The exact
comparisons are ``model32``/``model64`` (one process) and scripts/jax_equivalence_same_process.py;
scripts/jax_equivalence_rerun.py shows the variation with the experiment's code alone.
"""
import argparse
import json
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("check", choices=["model32", "model64", "adam", "sce", "released", "audit", "jaxpr"])
ap.add_argument("--experiment", required=True)
ap.add_argument("--params", default=None)
args = ap.parse_args()

import jax  # noqa: E402

if args.check in ("model64", "audit"):
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, args.experiment)
import dcrest_jax as DJ  # noqa: E402  (the experiment's model)
import jr  # noqa: E402          (its data windows, bounds, metrics)

import dcrest.jax as dj  # noqa: E402

D = jr.load("P_daymet", "all")
nb = len(D["ids"])
CFG = dj.CrestConfig()


def report(**kw):
    print(json.dumps({"check": args.check, "device": str(jax.devices()[0]),
                      "jax": jax.__version__, **kw}), flush=True)


def diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    out = {"array_equal": a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True)),
           "shape": list(a.shape), "dtype": str(a.dtype)}
    if a.shape != b.shape:                   # compare the common leading part
        out["shape_new"] = list(b.shape)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    both = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[both] - b[both])
    out["max_abs_diff"] = float(np.max(d, initial=0.0))
    out["share_identical"] = float(np.mean(a == b))
    return out


if args.check in ("model32", "model64"):
    ft = np.float64 if args.check == "model64" else np.float32
    X = np.load(f"{jr.OUT}/selected_daymet.npz")["params"]
    P, TA, PET, OBS = [jnp.asarray(np.asarray(a, ft)) for a in D["train"][:4]]
    msk = jnp.asarray(D["train"][4])
    area = jnp.asarray(np.asarray(D["area"], ft))
    theta = [jnp.asarray(np.asarray(X[:, i], ft)) for i in range(16)]
    assert dj.PARAM_NAMES == tuple(jr.KEYS)

    def ref_sim(th, area, P, TA, PET):
        return DJ.simulate(dict(zip(jr.KEYS, th)), area, P, TA, PET, remat=True, unroll=8, **jr.SIM)

    def new_sim(th, area, P, TA, PET):
        return dj.simulate(P, TA, PET, dict(zip(dj.PARAM_NAMES, th), area_km2=area), CFG,
                           remat=True, unroll=8)

    def ref_loss(th, area, P, TA, PET, obs, mask):
        return DJ.nse_loss_per_unit(ref_sim(th, area, P, TA, PET), obs, mask)[0].sum()

    def new_loss(th, area, P, TA, PET, obs, mask):
        return dj.nse_loss(new_sim(th, area, P, TA, PET), obs, mask)[0].sum()

    stack = lambda g: np.stack([np.asarray(x) for x in g], 1)                  # noqa: E731
    d5, d7 = (area, P, TA, PET), (area, P, TA, PET, OBS, msk)
    out = {}
    # (a) forcing passed as arguments of the compiled function, as the calibration driver does
    q_ref = np.asarray(jax.jit(ref_sim)(theta, *d5))
    out["simulate, data as arguments"] = diff(q_ref, jax.jit(new_sim)(theta, *d5))
    out["simulate, public call (own jit)"] = diff(q_ref, new_sim(theta, *d5))
    g_ref = stack(jax.jit(jax.grad(ref_loss))(theta, *d7))
    out["gradient, data as arguments"] = diff(g_ref, stack(jax.jit(jax.grad(new_loss))(theta, *d7)))
    # (b) forcing closed over (compile-time constants), as the experiment's audit does
    q_ref_c = np.asarray(jax.jit(lambda th: ref_sim(th, *d5))(theta))
    out["simulate, data closed over"] = diff(q_ref_c, jax.jit(lambda th: new_sim(th, *d5))(theta))
    g_ref_c = stack(jax.jit(jax.grad(lambda th: ref_loss(th, *d7)))(theta))
    out["gradient, data closed over"] = diff(
        g_ref_c, stack(jax.jit(jax.grad(lambda th: new_loss(th, *d7)))(theta)))
    # context: the experiment's own code, arguments against closure
    out["reference alone: simulate, arguments vs closure"] = diff(q_ref, q_ref_c)
    out["reference alone: gradient, arguments vs closure"] = diff(g_ref, g_ref_c)
    out["exact_zero_gradient_share"] = float(np.mean(g_ref == 0))
    report(precision=str(np.dtype(ft)), units=nb, days=int(P.shape[0]), **out)

elif args.check == "adam":
    A = np.load(f"{jr.OUT}/adam_P_daymet_all.npz", allow_pickle=True)
    P, TA, PET, OBS, msk = D["train"]
    res = dj.calibrate(P, TA, PET, OBS, D["area"], mask=msk, n_starts=6, seed=20261211,
                       log_every=256)
    out = {"best_loss": diff(A["best_loss"], res.loss), "ph3_params": diff(A["ph3_params"], res.params),
           "history": diff(A["hist"], res.history)}
    for ph in range(3):
        out[f"ph{ph}_params"] = diff(A[f"ph{ph}_params"], res.phase_params[ph])
    out["g0_zero_frac"] = diff(A["g0_zero_frac"], np.mean(res.grad0[0] == 0, 0))
    best, start = dj.select_best(res)
    np.savez("adam_result.npz", params=res.params, loss=res.loss, history=res.history,
             phase_params=res.phase_params, grad0=res.grad0, start=start)
    sel = np.load(f"{jr.OUT}/selected_daymet.npz")
    out["select_best: same start as the experiment's audit"] = f"{int(np.sum(start == sel['run']))} of {nb}"
    out["select_best: parameters"] = diff(sel["params"], dj.params.stack(best))
    Pe, TAe, PETe, OBSe, mte = D["test"]
    m = dj.summary(dj.simulate(Pe, TAe, PETe, best), OBSe, mte)
    out["median_test_nse_selected"] = float(np.nanmedian(m["nse"]))
    out["median_test_nse_selected_experiment"] = float(np.nanmedian(sel["test_nse"]))
    report(seconds=res.seconds, compile_seconds=res.compile_seconds, **out)

elif args.check == "sce":
    R = np.load(f"{jr.OUT}/sce_ngs8_seed0.npz", allow_pickle=True)
    J = json.load(open(f"{jr.OUT}/sce_ngs8_seed0.json"))
    P, TA, PET, OBS, msk = D["train"]
    res = dj.sce_ua(P, TA, PET, OBS, D["area"], mask=msk, n_complexes=8, max_evals=40000, seed=0,
                    log_every=10)
    h = J["history"]
    np.savez("sce_result.npz", params=res.params, loss=res.loss, evals=res.evals, history=res.history)
    out = {"final_params": diff(R["final_params"], res.params),
           "final_evals": diff(R["final_evals"], res.evals),
           "history_evals_mean": diff([x["evals_mean"] for x in h], res.history[:, 0]),
           "history_median_best_loss": diff([x["median_best_loss"] for x in h], res.history[:, 2])}
    p = dj.params.unstack(res.params.astype(np.float32), D["area"])
    for w in ("train", "test"):
        m = jr.metrics(np.asarray(dj.simulate(*D[w][:3], p)), D[w][3], D[w][4])
        out[f"final_{w}_nse"] = diff(R[f"final_{w}_nse"], m["nse"])
        out[f"median_{w}_nse"] = float(np.nanmedian(m["nse"]))
    report(seconds=res.seconds, shuffles=len(res.history) - 1,
           evals_mean=float(res.evals.mean()), **out)

elif args.check == "released":
    params, meta = dj.load_parameters(args.params)
    cfg = dj.config_from_meta(meta)
    assert list(meta["ids"]) == list(D["ids"])
    Pe, TAe, PETe, OBSe, mte = D["test"]
    t0 = time.time()
    q = np.asarray(dj.simulate(Pe, TAe, PETe, params, cfg))
    nse = jr.metrics(q, OBSe, mte)["nse"]
    own = dj.summary(q, OBSe, mte)
    stored = np.asarray(meta["metric_test_nse"])
    report(file=args.params, units=len(nse), config={"dt_hours": cfg.dt_hours, "uh_nstep": cfg.uh_nstep,
                                                    "uh_kmin_h": cfg.uh_kmin_h},
           bounds_equal_package_bounds=bool(cfg.bounds == dj.BOUNDS),
           median_test_nse=float(np.nanmedian(nse)), median_stored=float(np.nanmedian(stored)),
           max_abs_diff_to_stored=float(np.nanmax(np.abs(nse - stored))),
           n_within_1e_4=int(np.sum(np.abs(nse - stored) <= 1e-4)), n_finite=int(np.isfinite(nse).sum()),
           summary_equals_jr_metrics=bool(np.array_equal(own["nse"], nse, equal_nan=True)),
           median_test_kge=float(np.nanmedian(own["kge"])),
           max_abs_kge_diff_to_stored=float(np.nanmax(np.abs(own["kge"] - meta["metric_test_kge"]))),
           seconds=time.time() - t0)

elif args.check == "audit":
    X = np.load(f"{jr.OUT}/selected_daymet.npz")["params"].astype(np.float64)
    ref = json.load(open(f"{jr.OUT}/audit.json"))
    p = dj.params.unstack(X, D["area"].astype(np.float64))
    f64 = lambda a: np.asarray(a, np.float64)                                  # noqa: E731
    P, TA, PET, OBS, msk = D["train"]
    flags = dj.zero_gradient_flags(f64(P), f64(TA), f64(PET), f64(OBS), p, mask=msk)
    ref_flags = np.load(f"{jr.OUT}/zero_gradient_flags.npy")
    # the same derivative compiled in other ways: scan unroll, forcing as arguments or constants
    data = [jnp.asarray(f64(a)) for a in (D["area"], P, TA, PET, OBS)] + [jnp.asarray(msk)]
    theta = [jnp.asarray(X[:, i]) for i in range(16)]

    def total(th, area, P, TA, PET, obs, mask, unroll):
        q = DJ.simulate(dict(zip(jr.KEYS, th)), area, P, TA, PET, remat=True, unroll=unroll, **jr.SIM)
        return DJ.nse_loss_per_unit(q, obs, mask)[0].sum()

    variants = {}
    for unroll in (1, 8):
        g = jax.jit(jax.grad(lambda th, *d: total(th, *d, unroll)))(theta, *data)
        variants[f"experiment model, arguments, unroll {unroll}"] = np.stack([np.asarray(x) for x in g], 1) == 0
        g = jax.jit(jax.grad(lambda th: total(th, *data, unroll)))(theta)
        variants[f"experiment model, closed over, unroll {unroll}"] = np.stack([np.asarray(x) for x in g], 1) == 0
    Pe, TAe, PETe = (f64(a) for a in D["test"][:3])
    wb = dj.water_balance(Pe, TAe, PETe, p)
    report(zero_gradient_flags_equal=bool(np.array_equal(flags, ref_flags)),
           flags_differing=int(np.sum(flags != ref_flags)), flags_shape=list(flags.shape),
           flags_differing_by_variant={k: int(np.sum(v != ref_flags)) for k, v in variants.items()},
           flags_differing_from_library={k: int(np.sum(v != flags)) for k, v in variants.items()},
           zero_gradient_pct={k: float(100 * flags[:, i].mean()) for i, k in enumerate(dj.PARAM_NAMES)},
           zero_gradient_pct_experiment=ref["zero_gradient_pct"],
           water_balance_max_rel_residual=float(np.max(np.abs(wb))),
           water_balance_max_rel_residual_experiment=ref["water_balance_max_rel_residual"])

elif args.check == "jaxpr":
    # The Adam step of the experiment and the same step assembled from the package's functions the
    # way dcrest.jax.calibrate assembles them, traced on a small problem: is it one program?
    from dcrest.jax.calibrate import _adam_update
    from dcrest.jax.model import _run
    S, n, T = 2, 3, 40
    rng = np.random.default_rng(0)
    data = [jnp.asarray(x) for x in (
        np.full(S * n, 300.0, np.float32), rng.random((T, S * n)).astype(np.float32) * 5,
        rng.normal(5, 5, (T, S * n)).astype(np.float32), np.full((T, S * n), 2.0, np.float32),
        rng.random((T, S * n)).astype(np.float32), np.arange(T) >= 5)]
    raw = {k: jnp.asarray(np.tile(jr.raw_start(n)[k], S)) for k in jr.KEYS}

    def step(loss, update):
        def fn(raw, st, best, best_raw, lr, *d):
            (_, (per, valid)), g = jax.value_and_grad(loss, has_aux=True)(raw, *d)
            s = -per
            better = (s > best) & valid
            best_raw = {k: jnp.where(better, raw[k], best_raw[k]) for k in raw}
            best = jnp.where(better, s, best)
            raw, st = update(raw, g, st, lr)
            return raw, st, best, best_raw, g
        return fn

    def total(per, valid):
        pr, vr = per.reshape(S, n), valid.reshape(S, n)
        return jnp.sum(jnp.sum(jnp.where(vr, pr, 0.0), 1) / jnp.sum(vr, 1)), (per, valid)

    def ref_loss(raw, area, P, TA, PET, obs, mask):
        q = DJ.simulate(jr.phys_from_raw(raw), area, P, TA, PET, remat=True, unroll=8, **jr.SIM)
        return total(*DJ.nse_loss_per_unit(q, obs, mask))

    def new_loss(raw, area, P, TA, PET, obs, mask):
        q = _run(dj.to_physical(raw, dj.BOUNDS), area, P, TA, PET, remat=True, unroll=8, fluxes=False,
                 dt_hours=24.0, uh_nstep=30, uh_kmin_h=1.0)
        return total(*dj.nse_loss(q, obs, mask, 0.10, 730))

    a = (raw, jr.adam_init(raw), jnp.full(S * n, -jnp.inf, jnp.float32), dict(raw), jnp.float32(0.05), *data)
    j_ref = str(jax.make_jaxpr(step(ref_loss, jr.adam_update))(*a))
    j_new = str(jax.make_jaxpr(step(new_loss, lambda r, g, st, lr: _adam_update(r, g, st, lr, 0.9, 0.999, 1e-8)))(*a))
    report(adam_step_jaxpr_identical=j_ref == j_new, characters=[len(j_ref), len(j_new)])
