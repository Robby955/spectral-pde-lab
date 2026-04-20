"""Loss-balanced heat-PINN trainer (Wang-Teng-Perdikaris 2021/2022 style).

The vanilla soft-IC PINN loss ``L = L_res + lam * L_ic`` has a known
failure mode: the gradient norms of ``L_res`` and ``L_ic`` can differ
by orders of magnitude. Whichever term dominates the gradient swamps
the other one's signal, and training gets stuck.

Wang-Teng-Perdikaris (2022, arXiv:2203.07404) propose periodically
rebalancing ``lam`` so the gradient magnitudes of the two terms match.
The update rule, applied every `k` iterations:

    lam_new = ||grad_theta L_res|| / ||grad_theta L_ic||     (clipped)

with an exponential moving average so the weight doesn't thrash.

This module implements that adaptive weighting for the heat PINN soft
baseline. It's a direct test of whether the H=256 instability we saw
in the Modal GPU sweep is specifically a loss-imbalance pathology.
If loss-balancing recovers monotone scaling (accuracy improves with
H), we've reproduced the Wang et al. claim on a new problem.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import optax
from jax import random

from pinn.networks import init_siren
from pinn.pdes import heat

LAM_EMA = 0.9   # running-average smoothing for the adaptive weight
LAM_CLIP = (1e-3, 1e3)


def _sample_colloc(rng, n):
    k1, k2, k3 = random.split(rng, 3)
    x = random.uniform(k1, (n,))
    y = random.uniform(k2, (n,))
    t = random.uniform(k3, (n,)) * heat.T_MAX
    return jnp.stack([x, y, t], axis=-1)


def _sample_ic(rng, m):
    k1, k2 = random.split(rng, 2)
    x = random.uniform(k1, (m,))
    y = random.uniform(k2, (m,))
    return jnp.stack([x, y], axis=-1)


def _grad_norm(grads):
    """L2 norm of a Flax params-pytree gradient."""
    leaves = jax.tree_util.tree_leaves(grads)
    sq = sum(jnp.sum(l * l) for l in leaves)
    return jnp.sqrt(sq)


def train_heat_soft_balanced(
    seed: int = 0,
    hidden: int = 20,
    n_colloc: int = 1024,
    m_ic: int = 256,
    lr: float = 1e-3,
    iters: int = 2000,
    rebalance_every: int = 100,
    log_every: int = 200,
) -> dict:
    """Heat-PINN soft-IC with adaptive loss balancing.

    Returns the usual dict (final_rms, history, params, model). `history`
    entries are (iter, total_loss, lam, rms).
    """
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=3, out_dim=1)

    def loss_res_only(params, xyt_colloc):
        res = jax.vmap(lambda v: heat.heat_residual_soft(model, params, v))(xyt_colloc)
        return jnp.mean(res**2)

    def loss_ic_only(params, xy_ic):
        def ic_pt(xy):
            xyt = jnp.array([xy[0], xy[1], 0.0])
            from pinn.pdes.heat import _u0, heat_u_soft
            return (heat_u_soft(model, params, xyt) - _u0(xy[0], xy[1])) ** 2
        return jnp.mean(jax.vmap(ic_pt)(xy_ic))

    def total_loss(params, xyt_colloc, xy_ic, lam):
        return loss_res_only(params, xyt_colloc) + lam * loss_ic_only(params, xy_ic)

    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state, xyt_colloc, xy_ic, lam):
        loss_val, grads = jax.value_and_grad(total_loss)(
            params, xyt_colloc, xy_ic, lam
        )
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss_val

    @jax.jit
    def rebalance_lam(params, xyt_colloc, xy_ic, lam_prev):
        """Compute a new lam based on the gradient-norm ratio."""
        _, grads_res = jax.value_and_grad(loss_res_only)(params, xyt_colloc)
        _, grads_ic = jax.value_and_grad(loss_ic_only)(params, xy_ic)
        norm_res = _grad_norm(grads_res)
        norm_ic = _grad_norm(grads_ic) + 1e-12
        lam_new = norm_res / norm_ic
        lam_new = jnp.clip(lam_new, LAM_CLIP[0], LAM_CLIP[1])
        # EMA so the weight doesn't thrash on noise
        return LAM_EMA * lam_prev + (1.0 - LAM_EMA) * lam_new

    @jax.jit
    def eval_rms(params):
        return heat.heat_rms(lambda v: heat.heat_u_soft(model, params, v))

    lam = jnp.asarray(5.0)    # start at the hand-picked value
    history = []
    t0 = time.time()
    for it in range(iters):
        rng, k1, k2 = random.split(rng, 3)
        xyt = _sample_colloc(k1, n_colloc)
        xy = _sample_ic(k2, m_ic)
        params, opt_state, loss_val = step(params, opt_state, xyt, xy, lam)
        if (it + 1) % rebalance_every == 0:
            lam = rebalance_lam(params, xyt, xy, lam)
        if it % log_every == 0 or it == iters - 1:
            rms = float(eval_rms(params))
            history.append((it, float(loss_val), float(lam), rms))
    wall = time.time() - t0

    return {
        "final_rms": float(eval_rms(params)),
        "final_lam": float(lam),
        "history": history,
        "params": params,
        "model": model,
        "wall_sec": wall,
        "method": "soft_balanced",
    }
