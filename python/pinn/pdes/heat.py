"""Heat equation: u_t = alpha * Delta u on [0,1]^2 x [0, T_MAX].

BC: zero-Dirichlet on the spatial boundary.
IC: u(x, y, 0) = sin(pi x) sin(pi y).
Analytic: u(x, y, t) = sin(pi x) sin(pi y) exp(-2 pi^2 alpha t).

Hard-constraint ansatz (Lu-Pestourie 2021): IC and BC hold by construction.
    u_ansatz = u_0(x, y) + t * phi(x, y) * f_theta(x, y, t)
where phi(x, y) = sin(pi x) sin(pi y) vanishes on the BC. This is the
same ansatz as in the TS implementation; see ``src/lib/pinn/core.ts``.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from pinn.networks import Siren, siren_apply
from pinn.pdes._common import rms_on_grid_2d

ALPHA_HEAT: float = 0.04
T_MAX: float = 0.3
PI = jnp.pi


def heat_true(x: jax.Array, y: jax.Array, t: jax.Array) -> jax.Array:
    return jnp.sin(PI * x) * jnp.sin(PI * y) * jnp.exp(-2.0 * PI * PI * ALPHA_HEAT * t)


def _u0(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def _phi(x: jax.Array, y: jax.Array) -> jax.Array:
    """BC-vanishing factor for zero-Dirichlet on [0,1]^2."""
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def _to_net(xyt: jax.Array) -> jax.Array:
    """Scale (x, y, t) from physical [0,1]^2 x [0, T_MAX] to [-1, 1]^3."""
    return jnp.stack(
        [
            2.0 * xyt[0] - 1.0,
            2.0 * xyt[1] - 1.0,
            2.0 * xyt[2] / T_MAX - 1.0,
        ]
    )


# ---------------------------------------------------------------------------
# Soft-IC baseline
# ---------------------------------------------------------------------------


def heat_u_soft(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    return siren_apply(model, params, _to_net(xyt))[0]


def heat_residual_soft(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    du = jax.grad(lambda v: heat_u_soft(model, params, v))(xyt)
    u_t = du[2]
    hess = jax.hessian(lambda v: heat_u_soft(model, params, v))(xyt)
    return u_t - ALPHA_HEAT * (hess[0, 0] + hess[1, 1])


def heat_soft_loss(
    model: Siren,
    params: Any,
    xyt_colloc: jax.Array,
    xy_ic: jax.Array,
    lam_ic: float = 5.0,
) -> jax.Array:
    res = jax.vmap(lambda v: heat_residual_soft(model, params, v))(xyt_colloc)
    loss_res = jnp.mean(res**2)

    def ic_point(xy):
        xyt = jnp.array([xy[0], xy[1], 0.0])
        return (heat_u_soft(model, params, xyt) - _u0(xy[0], xy[1])) ** 2

    loss_ic = jnp.mean(jax.vmap(ic_point)(xy_ic))
    return loss_res + lam_ic * loss_ic


# ---------------------------------------------------------------------------
# Hard-constraint ansatz
# ---------------------------------------------------------------------------


def heat_u_hard(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    x, y, t = xyt[0], xyt[1], xyt[2]
    f = siren_apply(model, params, _to_net(xyt))[0]
    return _u0(x, y) + t * _phi(x, y) * f


def heat_residual_hard(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    du = jax.grad(lambda v: heat_u_hard(model, params, v))(xyt)
    u_t = du[2]
    hess = jax.hessian(lambda v: heat_u_hard(model, params, v))(xyt)
    return u_t - ALPHA_HEAT * (hess[0, 0] + hess[1, 1])


def heat_hard_residual_loss(
    model: Siren, params: Any, xyt_colloc: jax.Array
) -> jax.Array:
    res = jax.vmap(lambda v: heat_residual_hard(model, params, v))(xyt_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------


def heat_rms(u_pred_fn, t: float = T_MAX, grid_n: int = 32) -> jax.Array:
    return rms_on_grid_2d(u_pred_fn, heat_true, t=t, grid_n=grid_n)
