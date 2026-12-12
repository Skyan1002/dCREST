#!/usr/bin/env python3
"""Does the experiment's own Adam code, rerun, reproduce its stored history?

    python scripts/jax_equivalence_rerun.py EXPERIMENT_DIR OUT.npz NSTEP [twice]

Uses dcrest_jax.py and jr.py of the experiment directly, with the loop of adam_runs.py copied
verbatim and stopped after NSTEP steps of the first phase; dcrest.jax is not involved and nothing
is written to the experiment directory. Run it in several processes and compare the OUT files:
with default XLA settings on a GPU they differ (docs/jax_equivalence_report.md, Sect. 2); try
XLA_FLAGS=--xla_gpu_autotune_level=0. "twice" also compiles the step a second time in the process.
"""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
EXP = sys.argv[1]
sys.path.insert(0, EXP)
import dcrest_jax as DJ
import jr

out_path, NSTEP = sys.argv[2], int(sys.argv[3])
S, NIT, NPH = 6, 2048, 4
LR, JIT = (0.05, 0.030, 0.020, 0.012), (0.0, 0.60, 0.40, 0.25)
PER = NIT // NPH
D = jr.load("P_daymet", "all")
nb = len(D["ids"])
U = S * nb
tile = lambda a: np.tile(a, (1, S)) if a.ndim == 2 else np.tile(a, S)
P, TA, PET, OBS, msk = D["train"]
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
t0 = time.time()
comp = step.lower(raw, st, best, best_raw, lr0, *args).compile()
print(f"compiled in {time.time() - t0:.0f}s on {dev}", flush=True)
# the same executable twice on the same input
a = comp(raw, st, best, best_raw, lr0, *args)
b = comp(raw, st, best, best_raw, lr0, *args)
same_call = all(np.array_equal(np.asarray(a[4][k]), np.asarray(b[4][k])) for k in jr.KEYS) and \
    np.array_equal(np.asarray(a[2]), np.asarray(b[2]))
print("same executable, same input, two calls: identical =", same_call, flush=True)
if len(sys.argv) > 4:          # a second, separate compilation of the same function in this process
    comp2 = jax.jit(step.__wrapped__).lower(raw, st, best, best_raw, lr0, *args).compile()
    c = comp2(raw, st, best, best_raw, lr0, *args)
    same_comp = all(np.array_equal(np.asarray(a[4][k]), np.asarray(c[4][k])) for k in jr.KEYS) and \
        np.array_equal(np.asarray(a[2]), np.asarray(c[2]))
    print("two compilations in one process, same input: identical =", same_comp, flush=True)
hist, snap = [], {}
for it in range(NSTEP):
    lr = jnp.float32(jr.cosine_lr(LR[0], it, PER))
    raw, st, best, best_raw, g = comp(raw, st, best, best_raw, lr, *args)
    if it == 0:
        snap["g0"] = np.stack([np.asarray(g[k]) for k in jr.KEYS], -1)
        snap["best1"] = np.asarray(best)
    if it % 8 == 7:
        b_ = -np.asarray(best).reshape(S, nb)
        hist.append([it + 1] + [float(np.median(b_[s][np.isfinite(b_[s])])) for s in range(S)])
snap["hist"] = np.array(hist)
snap["best"] = np.asarray(best)
snap["raw"] = np.stack([np.asarray(raw[k]) for k in jr.KEYS], -1)
snap["raw0"] = np.stack([raw0[k] for k in jr.KEYS], -1)
np.savez(out_path, **snap)
A = np.load(f"{jr.OUT}/adam_P_daymet_all.npz", allow_pickle=True)["hist"][: len(hist)]
H = snap["hist"]
print("stored history rows reproduced exactly:", [bool(np.array_equal(A[i], H[i])) for i in range(len(H))])
print("max abs diff per row:", [float(np.max(np.abs(A[i] - H[i]))) for i in range(len(H))])
print("g0 zero fraction equals stored:", bool(np.array_equal(
    np.load(f"{jr.OUT}/adam_P_daymet_all.npz")["g0_zero_frac"], np.mean(snap["g0"].reshape(S, nb, -1)[0] == 0, 0))))
