"""Batched SCE-UA (Duan et al., 1992, 1994): one search per unit, all in one forward.

Settings of the dCREST paper's optimiser comparison: ``m = 2n + 1`` points per complex,
``q = n + 1`` per sub-complex drawn with the triangular probabilities, ``alpha = 1``,
``beta = 2n + 1`` evolution steps per complex and shuffle; the initial population is uniform in
the box plus the default starting point. An evolution step tries the reflection (a random point
of the complex's box when the reflection leaves the unit box), then the contraction, then a
random point. The three candidates are evaluated together and a unit is charged the 1, 2 or 3
evaluations a serial SCE-UA would have spent. Same loss and box as :func:`dcrest.jax.calibrate`.
"""
import time
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .calibrate import _host, nse_loss
from .model import CrestConfig, _run, default_unroll, snow_inputs
from .params import DEFAULTS, PARAM_NAMES, resolve_bounds


@dataclass
class SCEResult:
    """Outcome of :func:`sce_ua` for ``N`` units; columns in ``names`` order."""

    params: np.ndarray       #: (N, P) best physical parameters (float64)
    loss: np.ndarray         #: (N,) best training loss
    evals: np.ndarray        #: (N,) model evaluations charged to each unit
    history: np.ndarray      #: (shuffles + 1, 3): mean evaluations, seconds, median best loss
    seconds: float
    area_km2: np.ndarray
    names: Tuple[str, ...] = PARAM_NAMES
    elev_m: np.ndarray = None
    compile_seconds: float = 0.0


def sce_ua(precip, tair, pet, obs, area_km2, *, mask=None, n_complexes=8, max_evals=40000,
           seed=0, config=None, log_every=0, var_floor=0.10, doy=None, elev_m=None):
    """Calibrate every unit with its own SCE-UA search.

    Inputs as :func:`dcrest.jax.calibrate`. The search stops after the shuffle at which the mean
    number of evaluations per unit reaches ``max_evals``. ``seed`` selects the JAX random key
    ``PRNGKey(1000 + seed)``. ``log_every`` prints every that many shuffles. Every unit is
    searched, including those with too few observations for :func:`dcrest.jax.nse_loss` to call
    valid. Returns an :class:`SCEResult`; ``history[:, 1]`` and ``seconds`` exclude compilation,
    which ``compile_seconds`` reports.
    """
    cfg = CrestConfig() if config is None else config
    bounds = resolve_bounds(cfg)
    names = tuple(bounds)
    sim_kw = dict(dt_hours=float(cfg.dt_hours), uh_nstep=int(cfg.uh_nstep),
                  uh_kmin_h=float(cfg.uh_kmin_h), fluxes=False, remat=False,
                  unroll=default_unroll(), snow=cfg.snow)
    P, TA, PET, OBS = (_host(a) for a in (precip, tair, pet, obs))
    dtype = P.dtype
    TA, PET, OBS, area = (_host(a, dtype) for a in (TA, PET, OBS, area_km2))
    msk = np.ones(P.shape[0], bool) if mask is None else np.asarray(mask, bool)
    ngs, nb, n = int(n_complexes), P.shape[1], len(names)
    put = lambda a: jax.device_put(jnp.asarray(a))                             # noqa: E731
    data = [put(x) for x in (area, P, TA, PET, OBS, msk)]
    elev = None
    if cfg.snow == "snow17":
        elev = _host(elev_m, dtype) if elev_m is not None else None
        data.append({k: put(v) for k, v in snow_inputs(doy, elev, P.shape[0], dtype).items()})
    else:
        data.append({})
    LO = np.array([bounds[k][0] for k in names])
    HI = np.array([bounds[k][1] for k in names])
    lo, hi = put(LO.astype(dtype)), put(HI.astype(dtype))
    npg, nps, nspl = 2 * n + 1, n + 1, 2 * n + 1
    npt, eps = ngs * npg, 1e-6
    logtri = jnp.log(jnp.array([2.0 * (npg - i) / (npg * (npg + 1)) for i in range(npg)], dtype))

    def fitness(Ux, area, P, TA, PET, obs, mask, aux):
        """Ux (K, nb, n) in [0, 1] -> -loss (K, nb)."""
        K = Ux.shape[0]
        ph = lo + (hi - lo) * Ux.reshape(K * nb, n)
        p = {k: ph[:, i] for i, k in enumerate(names)}
        t = lambda a: jnp.tile(a, (1, K))                                      # noqa: E731
        auxk = {k: (jnp.tile(v, K) if k == "elev_m" else v) for k, v in aux.items()}
        q = _run(p, jnp.tile(area, K), t(P), t(TA), t(PET), auxk, **sim_kw)
        per, _ = nse_loss(q, t(obs), t(mask) if mask.ndim == 2 else mask, var_floor)
        return jnp.nan_to_num(-per.reshape(K, nb), nan=-1e9, neginf=-1e9, posinf=-1e9)

    fit_j = jax.jit(fitness)

    @jax.jit
    def cce(CU, CF, key, *d):
        """One evolution step in every complex and unit. CU (ngs, nb, npg, n) sorted best first."""
        k1, k2, k3 = jax.random.split(key, 3)
        g = jax.random.gumbel(k1, (ngs, nb, npg), dtype)
        _, sel = jax.lax.top_k(logtri + g, nps)                      # sampling without replacement
        worst = sel.max(-1)
        Us = jnp.take_along_axis(CU, sel[..., None], 2)
        Uw = jnp.take_along_axis(CU, worst[..., None, None], 2)[:, :, 0]
        Fw = jnp.take_along_axis(CF, worst[..., None], 2)[..., 0]
        cent = (Us.sum(2) - Uw) / (nps - 1)
        hl, hh = CU.min(2), CU.max(2)
        z1 = hl + (hh - hl) * jax.random.uniform(k2, (ngs, nb, n), dtype)
        z2 = hl + (hh - hl) * jax.random.uniform(k3, (ngs, nb, n), dtype)
        r = 2.0 * cent - Uw
        infeas = ((r < 0) | (r > 1)).any(-1, keepdims=True)
        r = jnp.clip(jnp.where(infeas, z1, r), eps, 1 - eps)
        c = jnp.clip(0.5 * (cent + Uw), eps, 1 - eps)
        z2 = jnp.clip(z2, eps, 1 - eps)
        f = fitness(jnp.concatenate([r, c, z2], 0), *d)
        fr, fc, fz = f[:ngs], f[ngs:2 * ngs], f[2 * ngs:]
        ok_r = fr > Fw
        ok_c = (~ok_r) & (fc > Fw)
        use_z = ~(ok_r | ok_c)
        newU = jnp.where(ok_r[..., None], r, jnp.where(ok_c[..., None], c, z2))
        newF = jnp.where(ok_r, fr, jnp.where(ok_c, fc, fz))
        ev = (1.0 + (~ok_r) + use_z).sum(0)
        oh = jnp.arange(npg) == worst[..., None]
        CU = jnp.where(oh[..., None], newU[:, :, None, :], CU)
        CF = jnp.where(oh, newF[..., None], CF)
        o = jnp.argsort(-CF, axis=2)
        return jnp.take_along_axis(CU, o[..., None], 2), jnp.take_along_axis(CF, o, 2), ev

    @jax.jit
    def shuffle(U, F):
        """Rank the population per unit and deal it into complexes: complex g holds ranks g, g+ngs, ..."""
        o = jnp.argsort(-F, axis=0)
        U = jnp.take_along_axis(U, o[..., None], 0)
        F = jnp.take_along_axis(F, o, 0)
        CU = U.reshape(npg, ngs, nb, n).transpose(1, 2, 0, 3)
        CF = F.reshape(npg, ngs, nb).transpose(1, 2, 0)
        return CU, CF

    key = jax.random.PRNGKey(1000 + seed)
    key, k0 = jax.random.split(key)
    U = jax.random.uniform(k0, (npt, nb, n), dtype)
    u0 = np.array([np.clip((DEFAULTS[k] - bounds[k][0]) / (bounds[k][1] - bounds[k][0]),
                           1e-4, 1 - 1e-4) for k in names], dtype)
    U = U.at[0].set(jnp.broadcast_to(u0, (nb, n)))
    # compile the three programs first, so that the clock below measures the search only
    tc = time.time()
    fit_c = fit_j.lower(U[:npg], *data).compile()
    CU0 = jnp.zeros((ngs, nb, npg, n), dtype)
    CF0 = jnp.zeros((ngs, nb, npg), dtype)
    cce_c = cce.lower(CU0, CF0, key, *data).compile()
    shuffle_c = shuffle.lower(U, jnp.zeros((npt, nb), dtype)).compile()
    t_compile = time.time() - tc
    t0 = time.time()
    F = jnp.concatenate([fit_c(U[a:a + npg], *data) for a in range(0, npt, npg)], 0)
    evals = np.full(nb, float(npt))
    hist, loop = [], 0

    def record():
        h = [float(evals.mean()), time.time() - t0, float(np.median(-np.asarray(F.max(0))))]
        hist.append(h)
        if log_every and loop % log_every == 0:
            print(f"shuffle {loop}  evaluations {h[0]:.0f}  median best loss {h[2]:.4f}  "
                  f"({h[1]:.0f} s)", flush=True)

    record()
    while evals.mean() < max_evals:
        loop += 1
        CU, CF = shuffle_c(U, F)
        for _ in range(nspl):
            key, k = jax.random.split(key)
            CU, CF, ev = cce_c(CU, CF, k, *data)
            evals += np.asarray(ev)
        U = CU.transpose(2, 0, 1, 3).reshape(npt, nb, n)
        F = CF.transpose(2, 0, 1).reshape(npt, nb)
        record()
    bi = np.asarray(F.argmax(0))
    best_u = np.asarray(U)[bi, np.arange(nb)]
    return SCEResult(params=LO + (HI - LO) * best_u, loss=-np.asarray(F.max(0)), evals=evals,
                     history=np.array(hist), seconds=time.time() - t0, area_km2=area,
                     names=names, elev_m=elev, compile_seconds=t_compile)


__all__ = ["sce_ua", "SCEResult"]
