"""2D Poisson: -Delta u = f on [0,1]^2.

BC: zero-Dirichlet on the boundary.
Source: f(x, y) = 2 pi^2 sin(pi x) sin(pi y).
Analytic: u(x, y) = sin(pi x) sin(pi y).

This is the simplest elliptic test: linear, known solution, clean BC.
The hard-constraint ansatz

    u_ansatz(x, y) = phi(x, y) * f_theta(x, y),   phi = sin(pi x) sin(pi y)

makes u vanish on the boundary by construction for any network f_theta.
No IC (static problem), no time. Architecture: 2-input 1-output SIREN.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from pinn.networks import Siren, siren_apply
from pinn.pdes._common import rms_on_grid_2d_static

PI = jnp.pi


def poisson_true(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def poisson_source(x: jax.Array, y: jax.Array) -> jax.Array:
    return 2.0 * PI * PI * jnp.sin(PI * x) * jnp.sin(PI * y)


def _phi(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def _to_net(xy: jax.Array) -> jax.Array:
    """Scale (x, y) from [0,1]^2 to [-1, 1]^2."""
    return jnp.stack([2.0 * xy[0] - 1.0, 2.0 * xy[1] - 1.0])


# ---------------------------------------------------------------------------
# Soft-BC baseline (Raissi-style, BC as a penalty)
# ---------------------------------------------------------------------------


def poisson_u_soft(model: Siren, params: Any, xy: jax.Array) -> jax.Array:
    return siren_apply(model, params, _to_net(xy))[0]


def poisson_residual_soft(model: Siren, params: Any, xy: jax.Array) -> jax.Array:
    """Residual (-Laplacian(u) - f)."""
    hess = jax.hessian(lambda v: poisson_u_soft(model, params, v))(xy)
    lap = hess[0, 0] + hess[1, 1]
    return -lap - poisson_source(xy[0], xy[1])


def poisson_soft_loss(
    model: Siren,
    params: Any,
    xy_colloc: jax.Array,
    xy_bc: jax.Array,
    lam_bc: float = 10.0,
) -> jax.Array:
    res = jax.vmap(lambda v: poisson_residual_soft(model, params, v))(xy_colloc)
    loss_res = jnp.mean(res**2)

    def bc_point(xy):
        return poisson_u_soft(model, params, xy) ** 2

    loss_bc = jnp.mean(jax.vmap(bc_point)(xy_bc))
    return loss_res + lam_bc * loss_bc


# ---------------------------------------------------------------------------
# Hard-constraint ansatz: BC exact
# ---------------------------------------------------------------------------


def poisson_u_hard(model: Siren, params: Any, xy: jax.Array) -> jax.Array:
    x, y = xy[0], xy[1]
    f = siren_apply(model, params, _to_net(xy))[0]
    return _phi(x, y) * f


def poisson_residual_hard(model: Siren, params: Any, xy: jax.Array) -> jax.Array:
    hess = jax.hessian(lambda v: poisson_u_hard(model, params, v))(xy)
    lap = hess[0, 0] + hess[1, 1]
    return -lap - poisson_source(xy[0], xy[1])


def poisson_hard_residual_loss(
    model: Siren, params: Any, xy_colloc: jax.Array
) -> jax.Array:
    res = jax.vmap(lambda v: poisson_residual_hard(model, params, v))(xy_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------


def poisson_rms(u_pred_fn, grid_n: int = 32) -> jax.Array:
    return rms_on_grid_2d_static(u_pred_fn, poisson_true, grid_n=grid_n)
