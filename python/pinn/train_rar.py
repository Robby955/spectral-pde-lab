"""Residual-Adaptive Refinement (RAR) trainer for Burgers.

Wu et al. 2023 "A Comprehensive Study of Non-Adaptive and Residual-
Based Adaptive Sampling for Physics-Informed Neural Networks"
(arXiv:2207.10289). RAR-D (distribution-based) is the variant used
here: every K iterations, resample collocation points weighted by
|residual|^gamma with gamma = 1 or 2.

For Burgers' equation with a forming near-shock at x ≈ 0.5, uniform
random sampling puts only a few points in the steep-gradient region.
RAR concentrates samples where the residual is largest — typically
the shock neighborhood — so the PINN has enough gradient information
to learn it.

This module implements RAR specifically for Burgers' equation
(2D input). Generalising to 3D problems is straightforward but not
needed for this experiment.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import optax
from jax import random

from pinn.networks import init_siren
from pinn.pdes import burgers as bu


def _sample_uniform(rng: jax.Array, n: int) -> jax.Array:
    k1, k2 = random.split(rng, 2)
    x = random.uniform(k1, (n,))
    t = random.uniform(k2, (n,)) * bu.T_MAX
    return jnp.stack([x, t], axis=-1)


def _pick_by_residual(
    pool_xt: jax.Array,
    residuals: jax.Array,
    n_keep: int,
    gamma: float = 1.0,
    rng: jax.Array | None = None,
) -> jax.Array:
    """Sample n_keep points from pool weighted by |residual|^gamma.

    With replacement, so hotspot points can be selected multiple times.
    Returns the (n_keep, 2) subset of pool_xt.
    """
    weights = jnp.abs(residuals) ** gamma
    # Normalise; prevent all-zero by adding a small floor
    weights = weights + 1e-12
    probs = weights / jnp.sum(weights)
    if rng is None:
        rng = random.PRNGKey(0)
    idx = random.choice(rng, pool_xt.shape[0], shape=(n_keep,), p=probs, replace=True)
    return pool_xt[idx]


def train_burgers_hard_rar(
    seed: int = 0,
    hidden: int = 32,
    n_pool: int = 20_000,
    n_colloc: int = 2_048,
    n_uniform: int = 512,        # keep some uniform samples alongside RAR
    rebalance_every: int = 100,
    gamma: float = 1.0,
    lr: float = 1e-3,
    iters: int = 2000,
    log_every: int = 200,
) -> dict:
    """Hard-constraint Burgers trainer with RAR-D sampling.

    Every `rebalance_every` iters: evaluate residual on a pool of
    `n_pool` uniform candidates, keep `n_colloc - n_uniform` points
    sampled by |residual|^gamma, plus `n_uniform` fresh uniform
    points. Train on the combined `n_colloc`-point batch for the next
    `rebalance_every` iters.
    """
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=2, out_dim=1)

    def loss_fn(params, xt_batch):
        return bu.burgers_hard_residual_loss(model, params, xt_batch)

    @jax.jit
    def residual_vmap(params, xt_pool):
        return jax.vmap(lambda v: bu.burgers_residual_hard(model, params, v))(xt_pool)

    opt = optax.adam(lr)
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, xt_batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, xt_batch)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    # Bootstrap: first rebalance needs a batch, use uniform
    rng, sub = random.split(rng)
    xt_batch = _sample_uniform(sub, n_colloc)

    t0 = time.time()
    history = []
    for it in range(iters):
        # Rebalance the collocation set periodically using residual-adaptive sampling
        if it % rebalance_every == 0 and it > 0:
            rng, k_pool, k_pick, k_uni = random.split(rng, 4)
            pool = _sample_uniform(k_pool, n_pool)
            res = residual_vmap(params, pool)
            rar_points = _pick_by_residual(
                pool, res, n_colloc - n_uniform, gamma=gamma, rng=k_pick,
            )
            uni_points = _sample_uniform(k_uni, n_uniform)
            xt_batch = jnp.concatenate([rar_points, uni_points], axis=0)

        params, opt_state, loss = step(params, opt_state, xt_batch)

        if it % log_every == 0 or it == iters - 1:
            history.append((it, float(loss)))

    wall = time.time() - t0
    # Evaluate against the Burgers FD reference solver
    final_rms = bu.burgers_rms_against_ref(
        lambda v: bu.burgers_u_hard(model, params, v),
    )
    return {
        "final_rms": float(final_rms),
        "history": history,
        "params": params,
        "model": model,
        "wall_sec": wall,
        "pde": "burgers",
        "method": "hard_rar",
    }
