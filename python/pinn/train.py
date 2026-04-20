"""Training loops for all 4 PDEs: heat, advection, Poisson, Schrodinger.

Each PDE has a ``train_<pde>_soft`` (Raissi-style, penalized IC/BC) and a
``train_<pde>_hard`` (ansatz with IC/BC exact). All use ``optax.adam(lr)``
with default bias-corrected form (matches the TS manual Adam) and fresh
sampling each iteration. Training step is ``jax.jit``-compiled so XLA
fuses residual + grad + Adam update into one kernel.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import optax
from jax import random

from pinn.networks import init_siren
from pinn.pdes import advection as adv
from pinn.pdes import heat
from pinn.pdes import poisson
from pinn.pdes import schrodinger as schr


# =============================================================================
# Shared helpers
# =============================================================================


def _sample_colloc_3d(rng: jax.Array, n: int, t_max: float) -> jax.Array:
    k1, k2, k3 = random.split(rng, 3)
    x = random.uniform(k1, (n,))
    y = random.uniform(k2, (n,))
    t = random.uniform(k3, (n,)) * t_max
    return jnp.stack([x, y, t], axis=-1)


def _sample_ic_2d(rng: jax.Array, m: int) -> jax.Array:
    k1, k2 = random.split(rng, 2)
    x = random.uniform(k1, (m,))
    y = random.uniform(k2, (m,))
    return jnp.stack([x, y], axis=-1)


def _sample_colloc_2d(rng: jax.Array, n: int) -> jax.Array:
    k1, k2 = random.split(rng, 2)
    x = random.uniform(k1, (n,))
    y = random.uniform(k2, (n,))
    return jnp.stack([x, y], axis=-1)


def _sample_bc_2d(rng: jax.Array, m: int) -> jax.Array:
    """Uniform samples on the boundary of [0,1]^2."""
    k1, k2 = random.split(rng, 2)
    edge = random.randint(k1, (m,), 0, 4)  # 0=bot, 1=top, 2=left, 3=right
    s = random.uniform(k2, (m,))
    x = jnp.where(edge == 0, s, jnp.where(edge == 1, s, jnp.where(edge == 2, 0.0, 1.0)))
    y = jnp.where(edge == 0, 0.0, jnp.where(edge == 1, 1.0, s))
    return jnp.stack([x, y], axis=-1)


def _basic_loop(
    loss_fn: Callable[[Any, tuple], jax.Array],
    sampler: Callable[[jax.Array], tuple],
    eval_fn: Callable[[Any], jax.Array],
    params: Any,
    rng: jax.Array,
    iters: int,
    log_every: int,
    lr: float,
):
    """Run ``iters`` Adam steps. ``loss_fn`` takes (params, batch)."""
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    history = []
    for it in range(iters):
        rng, sub = random.split(rng)
        batch = sampler(sub)
        params, opt_state, loss = step(params, opt_state, batch)
        if it % log_every == 0 or it == iters - 1:
            rms = float(eval_fn(params))
            history.append((it, float(loss), rms))
    return params, history


# =============================================================================
# Heat
# =============================================================================


def train_heat_soft(
    seed=0, hidden=20, n_colloc=1024, m_ic=256,
    lr=1e-3, lam_ic=5.0, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=3, out_dim=1)

    def loss_fn(params, batch):
        xyt, xy = batch
        return heat.heat_soft_loss(model, params, xyt, xy, lam_ic=lam_ic)

    def sampler(r):
        r1, r2 = random.split(r)
        return (_sample_colloc_3d(r1, n_colloc, heat.T_MAX), _sample_ic_2d(r2, m_ic))

    eval_fn = jax.jit(lambda p: heat.heat_rms(lambda v: heat.heat_u_soft(model, p, v)))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "heat", "method": "soft"}


def train_heat_hard(
    seed=0, hidden=20, n_colloc=1024,
    lr=1e-3, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=3, out_dim=1)

    def loss_fn(params, xyt):
        return heat.heat_hard_residual_loss(model, params, xyt)

    def sampler(r):
        return _sample_colloc_3d(r, n_colloc, heat.T_MAX)

    eval_fn = jax.jit(lambda p: heat.heat_rms(lambda v: heat.heat_u_hard(model, p, v)))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "heat", "method": "hard"}


# =============================================================================
# Advection (periodic Fourier features, SIREN 5 -> 1)
# =============================================================================


def train_adv_soft(
    seed=0, hidden=20, n_colloc=1024, m_ic=256,
    lr=1e-3, lam_ic=5.0, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=adv.FEATURE_DIM, out_dim=1)

    def loss_fn(params, batch):
        xyt, xy = batch
        return adv.adv_soft_loss(model, params, xyt, xy, lam_ic=lam_ic)

    def sampler(r):
        r1, r2 = random.split(r)
        return (_sample_colloc_3d(r1, n_colloc, adv.T_MAX), _sample_ic_2d(r2, m_ic))

    eval_fn = jax.jit(lambda p: adv.adv_rms(lambda v: adv.adv_u_soft(model, p, v)))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "advection", "method": "soft"}


def train_adv_hard(
    seed=0, hidden=20, n_colloc=1024,
    lr=1e-3, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=adv.FEATURE_DIM, out_dim=1)

    def loss_fn(params, xyt):
        return adv.adv_hard_residual_loss(model, params, xyt)

    def sampler(r):
        return _sample_colloc_3d(r, n_colloc, adv.T_MAX)

    eval_fn = jax.jit(lambda p: adv.adv_rms(lambda v: adv.adv_u_hard(model, p, v)))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "advection", "method": "hard"}


def train_adv_char(
    seed=0, hidden=20, n_colloc=1024,
    lr=1e-3, iters=2000, log_every=200,
) -> dict:
    """Characteristic-coordinate hard-constraint advection trainer.

    Anchors the ansatz at u_0(x - v t), not u_0(x). For linear advection
    with known velocity, the network only has to learn 0 on the residual.
    """
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=adv.FEATURE_DIM, out_dim=1)

    def loss_fn(params, xyt):
        return adv.adv_char_residual_loss(model, params, xyt)

    def sampler(r):
        return _sample_colloc_3d(r, n_colloc, adv.T_MAX)

    eval_fn = jax.jit(lambda p: adv.adv_rms(lambda v: adv.adv_u_char(model, p, v)))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "advection", "method": "char"}


# =============================================================================
# Poisson (static, SIREN 2 -> 1)
# =============================================================================


def train_poisson_soft(
    seed=0, hidden=20, n_colloc=1024, m_bc=256,
    lr=1e-3, lam_bc=10.0, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=2, out_dim=1)

    def loss_fn(params, batch):
        xy_c, xy_bc = batch
        return poisson.poisson_soft_loss(model, params, xy_c, xy_bc, lam_bc=lam_bc)

    def sampler(r):
        r1, r2 = random.split(r)
        return (_sample_colloc_2d(r1, n_colloc), _sample_bc_2d(r2, m_bc))

    eval_fn = jax.jit(lambda p: poisson.poisson_rms(lambda v: poisson.poisson_u_soft(model, p, v)))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "poisson", "method": "soft"}


def train_poisson_hard(
    seed=0, hidden=20, n_colloc=1024,
    lr=1e-3, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=2, out_dim=1)

    def loss_fn(params, xy):
        return poisson.poisson_hard_residual_loss(model, params, xy)

    def sampler(r):
        return _sample_colloc_2d(r, n_colloc)

    eval_fn = jax.jit(lambda p: poisson.poisson_rms(lambda v: poisson.poisson_u_hard(model, p, v)))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "poisson", "method": "hard"}


# =============================================================================
# Schrodinger (SIREN 3 -> 2 heads)
# =============================================================================


def train_schr_soft(
    seed=0, hidden=20, n_colloc=1024, m_ic=256,
    lr=1e-3, lam_ic=5.0, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=3, out_dim=2)

    def loss_fn(params, batch):
        xyt, xy = batch
        return schr.schr_soft_loss(model, params, xyt, xy, lam_ic=lam_ic)

    def sampler(r):
        r1, r2 = random.split(r)
        return (_sample_colloc_3d(r1, n_colloc, schr.T_MAX), _sample_ic_2d(r2, m_ic))

    eval_fn = jax.jit(
        lambda p: schr.schr_rms_complex(lambda v: schr.schr_u_soft(model, p, v))
    )

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "schrodinger", "method": "soft"}


def train_schr_hard(
    seed=0, hidden=20, n_colloc=1024,
    lr=1e-3, iters=2000, log_every=200,
) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=3, out_dim=2)

    def loss_fn(params, xyt):
        return schr.schr_hard_residual_loss(model, params, xyt)

    def sampler(r):
        return _sample_colloc_3d(r, n_colloc, schr.T_MAX)

    eval_fn = jax.jit(
        lambda p: schr.schr_rms_complex(lambda v: schr.schr_u_hard(model, p, v))
    )

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "schrodinger", "method": "hard"}


def train_schr_phase(
    seed=0, hidden=20, n_colloc=1024,
    lr=1e-3, iters=2000, log_every=200,
) -> dict:
    """Phase-anchored ansatz for Schrodinger ground-state problem.

    Uses the known eigenmode structure (u_0 is the ground eigenmode of
    -Delta on [0,1]^2) so the ansatz starts from the analytic phase-
    rotated state. Network learns residual corrections only.
    """
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=3, out_dim=2)

    def loss_fn(params, xyt):
        return schr.schr_phase_residual_loss(model, params, xyt)

    def sampler(r):
        return _sample_colloc_3d(r, n_colloc, schr.T_MAX)

    eval_fn = jax.jit(
        lambda p: schr.schr_rms_complex(lambda v: schr.schr_u_phase(model, p, v))
    )

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "schrodinger", "method": "phase"}


# =============================================================================
# Unified dispatch
# =============================================================================


def _train_generic_hard(
    u_fn, residual_loss, eval_fn, in_dim, out_dim,
    seed, hidden, n_colloc, t_max, lr, iters, log_every,
    pde_name, method_name,
) -> dict:
    """Shared core for residual-only hard-constraint trainers."""
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=in_dim, out_dim=out_dim)

    def loss_fn(params, xyt):
        return residual_loss(model, params, xyt)

    def sampler(r):
        return _sample_colloc_3d(r, n_colloc, t_max)

    jit_eval = jax.jit(lambda p: eval_fn(model, p))

    params, history = _basic_loop(
        loss_fn, sampler, jit_eval, params, rng, iters, log_every, lr,
    )
    return {"final_rms": float(jit_eval(params)), "history": history, "params": params,
            "model": model, "pde": pde_name, "method": method_name}


def train_gp_soft(seed=0, hidden=20, n_colloc=1024, m_ic=256,
                  lr=1e-3, lam_ic=5.0, iters=2000, log_every=200) -> dict:
    from pinn.pdes import gross_pitaevskii as gp

    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=3, out_dim=2)

    def loss_fn(params, batch):
        xyt, xy = batch
        return gp.gp_soft_loss(model, params, xyt, xy, lam_ic=lam_ic)

    def sampler(r):
        r1, r2 = random.split(r)
        return (_sample_colloc_3d(r1, n_colloc, gp.T_MAX), _sample_ic_2d(r2, m_ic))

    rms_fn = gp.gp_rms_vs_linear(gp.gp_u_soft)
    eval_fn = jax.jit(lambda p: rms_fn(model, p))

    params, history = _basic_loop(loss_fn, sampler, eval_fn, params, rng, iters, log_every, lr)
    return {"final_rms": float(eval_fn(params)), "history": history, "params": params,
            "model": model, "pde": "gross_pitaevskii", "method": "soft"}


def train_gp_hard(seed=0, hidden=20, n_colloc=1024,
                  lr=1e-3, iters=2000, log_every=200) -> dict:
    from pinn.pdes import gross_pitaevskii as gp
    rms_fn = gp.gp_rms_vs_linear(gp.gp_u_hard)
    return _train_generic_hard(
        gp.gp_u_hard, gp.gp_hard_residual_loss,
        rms_fn, 3, 2,
        seed, hidden, n_colloc, gp.T_MAX, lr, iters, log_every,
        "gross_pitaevskii", "hard",
    )


def train_gp_phase(seed=0, hidden=20, n_colloc=1024,
                   lr=1e-3, iters=2000, log_every=200) -> dict:
    from pinn.pdes import gross_pitaevskii as gp
    rms_fn = gp.gp_rms_vs_linear(gp.gp_u_phase)
    return _train_generic_hard(
        gp.gp_u_phase, gp.gp_phase_residual_loss,
        rms_fn, 3, 2,
        seed, hidden, n_colloc, gp.T_MAX, lr, iters, log_every,
        "gross_pitaevskii", "phase",
    )


def train_burgers_soft(seed=0, hidden=20, n_colloc=2048, m_ic=256, m_bc=64,
                       lr=1e-3, iters=2000, log_every=200) -> dict:
    from pinn.pdes import burgers as bu

    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=2, out_dim=1)

    def loss_fn(params, batch):
        xt_c, x_ic, t_bc = batch
        return bu.burgers_soft_loss(model, params, xt_c, x_ic, t_bc)

    def sampler(r):
        k1, k2, k3 = random.split(r, 3)
        x = random.uniform(k1, (n_colloc,))
        t = random.uniform(k2, (n_colloc,)) * bu.T_MAX
        xt_c = jnp.stack([x, t], axis=-1)
        x_ic = random.uniform(k3, (m_ic,))
        t_bc = random.uniform(k3, (m_bc,)) * bu.T_MAX
        return (xt_c, x_ic, t_bc)

    def eval_fn(params):
        return bu.burgers_rms_against_ref(
            lambda v: bu.burgers_u_soft(model, params, v),
        )

    opt = optax.adam(lr)
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    history = []
    for it in range(iters):
        rng, sub = random.split(rng)
        batch = sampler(sub)
        params, opt_state, loss = step(params, opt_state, batch)
        if it % log_every == 0 or it == iters - 1:
            rms = eval_fn(params)
            history.append((it, float(loss), rms))
    final_rms = eval_fn(params)
    return {"final_rms": float(final_rms), "history": history, "params": params,
            "model": model, "pde": "burgers", "method": "soft"}


def train_burgers_hard(seed=0, hidden=20, n_colloc=2048,
                       lr=1e-3, iters=2000, log_every=200) -> dict:
    from pinn.pdes import burgers as bu

    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=2, out_dim=1)

    def loss_fn(params, xt):
        return bu.burgers_hard_residual_loss(model, params, xt)

    def sampler(r):
        k1, k2 = random.split(r)
        x = random.uniform(k1, (n_colloc,))
        t = random.uniform(k2, (n_colloc,)) * bu.T_MAX
        return jnp.stack([x, t], axis=-1)

    def eval_fn(params):
        return bu.burgers_rms_against_ref(
            lambda v: bu.burgers_u_hard(model, params, v),
        )

    opt = optax.adam(lr)
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, xt):
        loss, grads = jax.value_and_grad(loss_fn)(params, xt)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    history = []
    for it in range(iters):
        rng, sub = random.split(rng)
        xt = sampler(sub)
        params, opt_state, loss = step(params, opt_state, xt)
        if it % log_every == 0 or it == iters - 1:
            rms = eval_fn(params)
            history.append((it, float(loss), rms))
    final_rms = eval_fn(params)
    return {"final_rms": float(final_rms), "history": history, "params": params,
            "model": model, "pde": "burgers", "method": "hard"}


TRAINERS = {
    ("heat", "soft"): train_heat_soft,
    ("heat", "hard"): train_heat_hard,
    ("advection", "soft"): train_adv_soft,
    ("advection", "hard"): train_adv_hard,
    ("advection", "char"): train_adv_char,
    ("poisson", "soft"): train_poisson_soft,
    ("poisson", "hard"): train_poisson_hard,
    ("schrodinger", "soft"): train_schr_soft,
    ("schrodinger", "hard"): train_schr_hard,
    ("schrodinger", "phase"): train_schr_phase,
    ("gross_pitaevskii", "soft"): train_gp_soft,
    ("gross_pitaevskii", "hard"): train_gp_hard,
    ("gross_pitaevskii", "phase"): train_gp_phase,
    ("burgers", "soft"): train_burgers_soft,
    ("burgers", "hard"): train_burgers_hard,
}


def train(pde: str, method: str, **kwargs) -> dict:
    """Dispatch: e.g. ``train("heat", "hard", seed=0, hidden=20)``."""
    key = (pde, method)
    if key not in TRAINERS:
        raise ValueError(f"unknown (pde, method) = {key}. valid: {list(TRAINERS)}")
    return TRAINERS[key](**kwargs)
