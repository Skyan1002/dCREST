#!/usr/bin/env python3
"""One process, two drivers: the experiment's loop (verbatim, shortened) and dcrest.jax, compared bitwise.

    python scripts/jax_equivalence_same_process.py EXPERIMENT_DIR adam NIT
        Adam: the loop of adam_runs.py with NIT steps in 4 phases vs dcrest.jax.calibrate
    python scripts/jax_equivalence_same_process.py EXPERIMENT_DIR sce MAX_EVALS
        SCE-UA: the functions and the loop of sce_jax.py vs dcrest.jax.sce_ua

Compilations in one process share XLA's choices, so this comparison is exact where a comparison
with a stored file is not (docs/jax_equivalence_report.md). Prints one JSON line; nothing is
written to the experiment directory.
"""
import json, sys, time
import numpy as np
import jax, jax.numpy as jnp
EXP = sys.argv[1]
sys.path.insert(0, EXP)
import dcrest_jax as DJ
import jr
import dcrest.jax as dj

what, arg = sys.argv[2], int(sys.argv[3])
D = jr.load("P_daymet", "all")
nb = len(D["ids"])
P, TA, PET, OBS, msk = D["train"]
eq = lambda a, b: bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
out = {"what": what, "device": str(jax.devices()[0])}

if what == "adam":
    S, NIT, NPH = 6, arg, 4
    LR, JIT = (0.05, 0.030, 0.020, 0.012), (0.0, 0.60, 0.40, 0.25)
    PER = NIT // NPH
    U = S * nb
    tile = lambda a: np.tile(a, (1, S)) if a.ndim == 2 else np.tile(a, S)
    dev = jax.devices()[0]
    put = lambda a: jax.device_put(jnp.asarray(a), dev)
    args = [put(x) for x in (tile(D["area"]), tile(P), tile(TA), tile(PET), tile(OBS), msk)]
    key = jax.random.PRNGKey(20261211)
    key, *ks = jax.random.split(key, S + 1)
    raw0 = {k: np.concatenate([jr.raw_start(nb)[k] if s == 0 else jr.raw_start(nb, ks[s], 0.5)[k]
                               for s in range(S)]) for k in jr.KEYS}
    raw = {k: put(v) for k, v in raw0.items()}

    def loss_fn(raw, area, P, TA, PET, obs, mask):
        q = DJ.simulate(jr.phys_from_raw(raw), area, P, TA, PET, remat=True, unroll=8, **jr.SIM)
        per, valid = DJ.nse_loss_per_unit(q, obs, mask)
        pr, vr = per.reshape(S, nb), valid.reshape(S, nb)
        tot = jnp.sum(jnp.sum(jnp.where(vr, pr, 0.0), 1) / jnp.sum(vr, 1))
        return tot, (per, valid)

    @jax.jit
    def step(raw, st, best, best_raw, lr, *data):
        (_, (per, valid)), g = jax.value_and_grad(loss_fn, has_aux=True)(raw, *data)
        s = -per
        better = (s > best) & valid
        best_raw = {k: jnp.where(better, raw[k], best_raw[k]) for k in raw}
        best = jnp.where(better, s, best)
        raw, st = jr.adam_update(raw, g, st, lr)
        return raw, st, best, best_raw, g

    best = put(np.full(U, -np.inf, np.float32))
    best_raw = dict(raw)
    st = jr.adam_init(raw)
    lr0 = jnp.float32(LR[0])
    comp = step.lower(raw, st, best, best_raw, lr0, *args).compile()
    hist, phase_raw, g0 = [], [], None
    t0 = time.time()
    for ph in range(NPH):
        if ph:
            key, k = jax.random.split(key)
            z = jax.random.normal(k, (len(jr.KEYS), U), jnp.float32)
            raw = {k_: best_raw[k_] + JIT[ph] * z[i] for i, k_ in enumerate(jr.KEYS)}
        st = jr.adam_init(raw)
        for it in range(PER):
            lr = jnp.float32(jr.cosine_lr(LR[ph], it, PER))
            raw, st, best, best_raw, g = comp(raw, st, best, best_raw, lr, *args)
            if g0 is None:
                g0 = {k: np.asarray(v) for k, v in g.items()}
            gi = ph * PER + it
            if gi % 8 == 7 or it == PER - 1:
                b = -np.asarray(best).reshape(S, nb)
                hist.append([gi + 1] + [float(np.median(b[s][np.isfinite(b[s])])) for s in range(S)])
        jax.block_until_ready(best)
        phase_raw.append({k: np.asarray(v) for k, v in best_raw.items()})
    ref = {"best_loss": -np.asarray(best).reshape(S, nb), "hist": np.array(hist)}
    for ph in range(NPH):
        r = {k: put(v) for k, v in phase_raw[ph].items()}
        ref[f"ph{ph}_params"] = np.stack([np.asarray(jr.phys_from_raw(r)[k]) for k in jr.KEYS], -1).reshape(S, nb, -1)
    ref["g0"] = np.stack([g0[k] for k in jr.KEYS], -1).reshape(S, nb, -1)
    out["experiment_loop_seconds"] = time.time() - t0
    del comp, args, raw, best, best_raw, st, g, r, z      # free the device memory of the first driver
    import gc
    gc.collect()
    res = dj.calibrate(P, TA, PET, OBS, D["area"], mask=msk, n_starts=S, seed=20261211,
                       schedule=dj.AdamSchedule(iterations=NIT))
    out.update(steps=NIT, best_loss_equal=eq(ref["best_loss"], res.loss), history_equal=eq(ref["hist"], res.history),
               grad0_equal=eq(ref["g0"], res.grad0),
               phase_params_equal=[eq(ref[f"ph{ph}_params"], res.phase_params[ph]) for ph in range(NPH)],
               params_equal=eq(ref["ph3_params"], res.params),
               max_abs_diff_best_loss=float(np.nanmax(np.abs(np.where(np.isfinite(ref["best_loss"]), ref["best_loss"] - res.loss, 0)))),
               median_best_loss=float(np.median(res.loss[np.isfinite(res.loss)])))
else:
    max_evals, seed, ngs = arg, 0, 8
    n = len(jr.KEYS)
    put = lambda a: jax.device_put(jnp.asarray(a))
    data = [put(x) for x in (D["area"], P, TA, PET, OBS, msk)]
    lo, hi = put(jr.LO.astype(np.float32)), put(jr.HI.astype(np.float32))
    npg, nps, nspl = 2 * n + 1, n + 1, 2 * n + 1
    npt, eps = ngs * npg, 1e-6
    logtri = jnp.log(jnp.array([2.0 * (npg - i) / (npg * (npg + 1)) for i in range(npg)], jnp.float32))
    src = open(f"{EXP}/sce_jax.py").read()
    ns = dict(jax=jax, jnp=jnp, np=np, DJ=DJ, jr=jr, lo=lo, hi=hi, nb=nb, n=n, ngs=ngs, npg=npg, nps=nps, eps=eps,
              logtri=logtri)
    exec(src[src.index("def fitness("):src.index("key = jax.random.PRNGKey(1000 + seed)")], ns)   # fitness, cce, shuffle
    fit_j, cce, shuffle = ns["fit_j"], ns["cce"], ns["shuffle"]
    key = jax.random.PRNGKey(1000 + seed)
    key, k0 = jax.random.split(key)
    U = jax.random.uniform(k0, (npt, nb, n))
    u0 = np.array([np.clip((jr.START[k] - jr.BOUNDS[k][0]) / (jr.BOUNDS[k][1] - jr.BOUNDS[k][0]), 1e-4, 1 - 1e-4)
                   for k in jr.KEYS], np.float32)
    U = U.at[0].set(jnp.broadcast_to(u0, (nb, n)))
    t0 = time.time()
    F = jnp.concatenate([fit_j(U[a:a + 33], *data) for a in range(0, npt, 33)], 0)
    evals = np.full(nb, float(npt))
    hist = [[float(evals.mean()), float(np.median(-np.asarray(F.max(0))))]]
    while evals.mean() < max_evals:
        CU, CF = shuffle(U, F)
        for _ in range(nspl):
            key, k = jax.random.split(key)
            CU, CF, ev = cce(CU, CF, k, *data)
            evals += np.asarray(ev)
        U = CU.transpose(2, 0, 1, 3).reshape(npt, nb, n)
        F = CF.transpose(2, 0, 1).reshape(npt, nb)
        hist.append([float(evals.mean()), float(np.median(-np.asarray(F.max(0))))])
    bi = np.asarray(F.argmax(0))
    ref_params = jr.LO + (jr.HI - jr.LO) * np.asarray(U)[bi, np.arange(nb)]
    out["experiment_loop_seconds"] = time.time() - t0
    res = dj.sce_ua(P, TA, PET, OBS, D["area"], mask=msk, n_complexes=ngs, max_evals=max_evals, seed=seed)
    J = json.load(open(f"{jr.OUT}/sce_ngs8_seed0.json"))["history"][: len(hist)]
    out.update(max_evals=max_evals, shuffles=len(hist) - 1, params_equal=eq(ref_params, res.params),
               loss_equal=eq(-np.asarray(F.max(0)), res.loss), evals_equal=eq(evals, res.evals),
               history_equal=eq(np.array(hist), res.history[:, [0, 2]]),
               stored_history_rows_reproduced=[bool(h["evals_mean"] == r[0] and h["median_best_loss"] == r[1])
                                               for h, r in zip(J, hist)],
               evals_mean=float(res.evals.mean()), median_best_loss=float(np.median(res.loss)))
print(json.dumps(out), flush=True)
