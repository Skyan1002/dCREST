"""Multi-start Adam calibration, all starts and all catchments in one batch.

The driver of Sect. 4.2 of the dCREST paper: every start runs the same schedule of phases; a
phase restarts each unit from its best iterate so far, perturbed in the unconstrained variables,
and anneals the learning rate on a cosine. Each unit keeps the iterate with its lowest training
loss. The ``n_starts`` runs are stacked side by side (``n_starts * N`` units) and the objective is
the sum over starts of the mean loss over valid units, so every unit receives the gradient it
would receive in a run of its own.
"""
import time
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .kernels import clamp_min
from .model import CrestConfig, _run, default_unroll, snow_inputs
from .params import PARAM_NAMES, default_raw, resolve_bounds, to_physical, unstack

HISTORY_EVERY = 8          # steps between two records of the loss history


def nse_loss(sim, obs, mask=None, var_floor=0.10, min_obs=730):
    """Per-unit calibration loss ``1 - NSE`` with the observed variance floored.

    ``MSE / max(var(obs), var_floor)`` over the days where the observation is finite and ``mask``
    (``(T,)`` or ``(T, N)``) is true; the floor (mm2 per step2) keeps nearly flat hydrographs from
    dominating a mean over catchments. Returns ``(loss, valid)``; ``valid`` marks units with at
    least ``min_obs`` such days.
    """
    m = jnp.isfinite(obs) & jnp.isfinite(sim)
    if mask is not None:
        m = m & (mask[:, None] if mask.ndim == 1 else mask)
    n = clamp_min(m.sum(0), 1)
    om = jnp.where(m, obs, 0.0).sum(0) / n
    oc = jnp.where(m, obs - om[None, :], 0.0)
    var = clamp_min((oc ** 2).sum(0) / n, var_floor)
    resid = jnp.where(m, sim - obs, 0.0)
    return ((resid ** 2).sum(0) / n) / var, m.sum(0) >= min_obs


@dataclass(frozen=True)
class AdamSchedule:
    """Adam settings of a multi-phase run (defaults: the schedule of the paper).

    ``iterations`` steps are split evenly over ``phases``. Phase ``i`` starts at learning rate
    ``lr[i]`` and decays on a cosine to ``lr_floor * lr[i]``; from the second phase on it restarts
    from each unit's best iterate plus ``jitter[i]`` standard-normal noise in the unconstrained
    variables. Start 0 begins at the default values, the other starts at those values plus
    ``start_jitter`` standard-normal noise.
    """

    iterations: int = 2048
    phases: int = 4
    lr: Tuple[float, ...] = (0.05, 0.030, 0.020, 0.012)
    jitter: Tuple[float, ...] = (0.0, 0.60, 0.40, 0.25)
    lr_floor: float = 0.1
    start_jitter: float = 0.5
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    def __post_init__(self):
        if self.phases < 1 or self.iterations < self.phases:
            raise ValueError("need at least one iteration in each of at least one phase")
        if len(self.lr) < self.phases or len(self.jitter) < self.phases:
            raise ValueError("lr and jitter need one value per phase")

    def phase_lengths(self):
        """Iterations per phase; the first ``iterations % phases`` phases get one more."""
        q, r = divmod(self.iterations, self.phases)
        return [q + (1 if i < r else 0) for i in range(self.phases)]

    def learning_rate(self, phase, it):
        """Learning rate at step ``it`` of ``phase`` (torch ``CosineAnnealingLR``)."""
        base, T = self.lr[phase], self.phase_lengths()[phase]
        lo = self.lr_floor * base
        return lo + (base - lo) * (1 + np.cos(np.pi * it / T)) / 2


@dataclass
class CalibrationResult:
    """Outcome of :func:`calibrate`; ``S`` starts, ``N`` units, ``P`` parameters in ``names`` order."""

    params: np.ndarray           #: (S, N, P) best physical parameters of every start
    loss: np.ndarray             #: (S, N) best training loss; inf where a unit was never valid
    history: np.ndarray          #: (records, 1 + S): step, median best loss of every start
    phase_params: np.ndarray     #: (phases, S, N, P) best physical parameters at each phase end
    grad0: np.ndarray            #: (S, N, P) first-step gradient w.r.t. the unconstrained values
    seconds: float               #: optimisation wall-clock, compilation excluded
    compile_seconds: float
    phase_seconds: Tuple[float, ...]
    area_km2: np.ndarray
    names: Tuple[str, ...] = PARAM_NAMES
    history_seconds: np.ndarray = None   #: (records,) wall-clock of every history record
    elev_m: np.ndarray = None            #: (N,) elevations (Snow-17 configuration)
    config: CrestConfig = None


def _adam_init(raw):
    z = {k: jnp.zeros_like(v) for k, v in raw.items()}
    return {"m": z, "v": dict(z), "t": jnp.zeros((), jnp.int32)}


def _adam_update(raw, g, st, lr, b1, b2, eps):
    """One Adam step with the arithmetic of ``torch.optim.Adam``."""
    t = st["t"] + 1
    m = {k: b1 * st["m"][k] + (1 - b1) * g[k] for k in raw}
    v = {k: b2 * st["v"][k] + (1 - b2) * g[k] ** 2 for k in raw}
    bc1 = 1 - b1 ** t.astype(lr.dtype)
    bc2 = 1 - b2 ** t.astype(lr.dtype)
    new = {k: raw[k] - lr / bc1 * m[k] / (jnp.sqrt(v[k]) / jnp.sqrt(bc2) + eps) for k in raw}
    return new, {"m": m, "v": v, "t": t}


def _host(x, dtype=None):
    x = np.asarray(x)
    if dtype is None:        # float64 stays float64 only when JAX runs in double precision
        dtype = jax.dtypes.canonicalize_dtype(x.dtype) if x.dtype.kind == "f" else x.dtype
    return x.astype(dtype, copy=False)


def calibrate(precip, tair, pet, obs, area_km2, *, mask=None, n_starts=10,
              schedule=AdamSchedule(), seed=20261211, config=None, log_every=0,
              var_floor=0.10, min_obs=730, doy=None, elev_m=None):
    """Calibrate the parameters of every unit from ``n_starts`` starting points.

    Parameters
    ----------
    precip, tair, pet, obs
        ``(T, N)`` arrays; ``obs`` may contain NaN. Include the warm-up in the series and
        exclude it from the loss with ``mask``.
    area_km2
        ``(N,)`` drainage areas.
    mask
        ``(T,)`` or ``(T, N)`` boolean, true on the days that enter the loss; ``None`` uses all.
    n_starts, schedule, seed
        Number of starts, the :class:`AdamSchedule`, and the seed of the JAX random keys that
        draw the start and restart perturbations.
    config
        A :class:`CrestConfig`; its snow scheme fixes the parameters and its ``bounds`` (default:
        the ranges of the scheme, :func:`dcrest.jax.resolve_bounds`) the box.
    doy, elev_m
        Day of the year ``(T,)`` and mean elevation ``(N,)`` [m]; Snow-17 configuration only.
    log_every
        Print progress every this many steps (0: silent).
    var_floor, min_obs
        Passed to :func:`nse_loss`; units with fewer than ``min_obs`` loss days are not fitted.

    Returns
    -------
    :class:`CalibrationResult`. Use :func:`select_best` for one set per unit.
    """
    cfg = CrestConfig() if config is None else config
    sched = schedule
    bounds = resolve_bounds(cfg)
    names = tuple(bounds)
    sim_kw = dict(dt_hours=float(cfg.dt_hours), uh_nstep=int(cfg.uh_nstep),
                  uh_kmin_h=float(cfg.uh_kmin_h), fluxes=False, snow=cfg.snow)
    P, TA, PET, OBS = (_host(a) for a in (precip, tair, pet, obs))
    dtype = P.dtype
    TA, PET, OBS, area = (_host(a, dtype) for a in (TA, PET, OBS, area_km2))
    T, nb = P.shape
    if not (TA.shape == PET.shape == OBS.shape == P.shape) or area.shape != (nb,):
        raise ValueError("precip, tair, pet and obs must share one (T, N) shape and area_km2 "
                         "must be (N,)")
    msk = np.ones(T, bool) if mask is None else np.asarray(mask, bool)
    S, U, unroll = int(n_starts), int(n_starts) * nb, default_unroll()
    tile = lambda a: np.tile(a, (1, S)) if a.ndim == 2 else np.tile(a, S)      # noqa: E731
    put = lambda a: jax.device_put(jnp.asarray(a))                             # noqa: E731
    args = [put(x) for x in (tile(area), tile(P), tile(TA), tile(PET), tile(OBS),
                             tile(msk) if msk.ndim == 2 else msk)]
    elev = None
    if cfg.snow == "snow17":
        elev = _host(elev_m, dtype) if elev_m is not None else None
        aux = snow_inputs(doy, None if elev is None else tile(elev), T, dtype)
        args.append({k: put(v) for k, v in aux.items()})
    else:
        args.append({})

    # starting points: start 0 at the default values, the others jittered around them
    key = jax.random.PRNGKey(seed)
    key, *start_keys = jax.random.split(key, S + 1)
    starts = []
    for s in range(S):
        raw_s = default_raw(nb, bounds, dtype)
        if s and sched.start_jitter:
            z = np.asarray(jax.random.normal(start_keys[s], (len(names), nb), dtype))
            raw_s = {k: raw_s[k] + sched.start_jitter * z[i] for i, k in enumerate(names)}
        starts.append(raw_s)
    raw = {k: put(np.concatenate([r[k] for r in starts])) for k in names}

    def objective(raw, area, P, TA, PET, obs, mask, aux):
        q = _run(to_physical(raw, bounds), area, P, TA, PET, aux, remat=True, unroll=unroll,
                 **sim_kw)
        per, valid = nse_loss(q, obs, mask, var_floor, min_obs)
        pr, vr = per.reshape(S, nb), valid.reshape(S, nb)
        tot = jnp.sum(jnp.sum(jnp.where(vr, pr, 0.0), 1) / jnp.sum(vr, 1))
        return tot, (per, valid)

    @jax.jit
    def step(raw, st, best, best_raw, lr, *data):
        (_, (per, valid)), g = jax.value_and_grad(objective, has_aux=True)(raw, *data)
        s = -per
        better = (s > best) & valid          # the iterate just scored, before the update moves it
        best_raw = {k: jnp.where(better, raw[k], best_raw[k]) for k in raw}
        best = jnp.where(better, s, best)
        raw, st = _adam_update(raw, g, st, lr, sched.beta1, sched.beta2, sched.eps)
        return raw, st, best, best_raw, g

    best = put(np.full(U, -np.inf, dtype))
    best_raw = dict(raw)
    st = _adam_init(raw)
    t0 = time.time()
    compiled = step.lower(raw, st, best, best_raw, jnp.asarray(sched.lr[0], dtype), *args).compile()
    t_compile = time.time() - t0

    def medians():
        b = -np.asarray(best).reshape(S, nb)
        return [float(np.median(r[np.isfinite(r)])) if np.isfinite(r).any() else float("nan")
                for r in b]

    hist, hist_t, phase_raw, phase_sec, g0, done = [], [], [], [], None, 0
    t0 = time.time()
    for ph, n_it in enumerate(sched.phase_lengths()):
        if ph:
            key, k = jax.random.split(key)
            z = jax.random.normal(k, (len(names), U), dtype)
            raw = {k_: best_raw[k_] + sched.jitter[ph] * z[i] for i, k_ in enumerate(names)}
        st = _adam_init(raw)
        for it in range(n_it):
            lr = jnp.asarray(sched.learning_rate(ph, it), dtype)
            raw, st, best, best_raw, g = compiled(raw, st, best, best_raw, lr, *args)
            if g0 is None:
                g0 = {k: np.asarray(v) for k, v in g.items()}
            gi = done + it
            if gi % HISTORY_EVERY == HISTORY_EVERY - 1 or it == n_it - 1:
                hist.append([gi + 1] + medians())
                hist_t.append(time.time() - t0)
            if log_every and it % log_every == 0:
                print(f"phase {ph} step {gi:5d}  median best loss of start 0 "
                      f"{hist[-1][1] if hist else float('nan'):.4f}  ({time.time() - t0:.0f} s)",
                      flush=True)
        done += n_it
        jax.block_until_ready(best)
        phase_sec.append(time.time() - t0)
        phase_raw.append({k: np.asarray(v) for k, v in best_raw.items()})
    t_run = time.time() - t0

    def physical(raw_np):
        phys = to_physical({k: put(v) for k, v in raw_np.items()}, bounds)
        return np.stack([np.asarray(phys[k]) for k in names], -1).reshape(S, nb, -1)

    phase_params = np.stack([physical(r) for r in phase_raw])
    return CalibrationResult(
        params=phase_params[-1], loss=-np.asarray(best).reshape(S, nb), history=np.array(hist),
        phase_params=phase_params,
        grad0=np.stack([g0[k] for k in names], -1).reshape(S, nb, -1),
        seconds=t_run, compile_seconds=t_compile, phase_seconds=tuple(phase_sec), area_km2=area,
        names=names, history_seconds=np.array(hist_t), elev_m=elev, config=cfg)


def select_best(result):
    """One parameter set per unit: the start with the best training NSE.

    The lowest training loss is the highest training NSE, because the variance floor rescales a
    unit's loss by a constant. Returns ``(params, start)``: a parameter dict of ``(N,)`` NumPy
    arrays including ``area_km2`` (and ``elev_m`` for Snow-17), ready for
    :func:`dcrest.jax.simulate` and :func:`dcrest.jax.save_parameters`, and the index of the
    chosen start per unit.
    """
    loss = np.where(np.isfinite(result.loss), result.loss, np.inf)
    start = np.argmin(loss, 0)
    chosen = result.params[start, np.arange(loss.shape[1])]
    return unstack(chosen, result.area_km2, result.names, result.elev_m), start


__all__ = ["nse_loss", "AdamSchedule", "CalibrationResult", "calibrate", "select_best"]
