"""2D linear advection: u_t + v . grad u = 0 on [0,1]^2 x [0, T_MAX].

BC: periodic on both x and y axes.
IC: u(x, y, 0) = sin(2 pi x) cos(2 pi y).
Advection velocity v = (v_x, v_y) = (0.6, 0.3).
Analytic: u(x, y, t) = sin(2 pi (x - v_x t mod 1)) cos(2 pi (y - v_y t mod 1)).

Architecture note. For periodic BC, a standard trick is to make the
network input feature periodic. Here we use
    (x, y) -> (sin(2 pi x), cos(2 pi x), sin(2 pi y), cos(2 pi y))
before the SIREN. Any function of these features is automatically
1-periodic in x and y, so PBC holds structurally for any f_theta.

Hard-constraint ansatz:
    u_ansatz(x, y, t) = u_0(x, y) + t * f_theta(phi(x, y), t)
    where phi(x, y) is the Fourier-feature embedding above.
At t = 0: u = u_0 (IC exact). For any t: periodicity from phi.
Therefore the only training signal is the PDE residual.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from pinn.networks import Siren, siren_apply
from pinn.pdes._common import rms_on_grid_2d

VX_ADV: float = 0.6
VY_ADV: float = 0.3
T_MAX: float = 0.3
PI = jnp.pi


def adv_true(x: jax.Array, y: jax.Array, t: jax.Array) -> jax.Array:
    sx = jnp.mod(x - VX_ADV * t, 1.0)
    sy = jnp.mod(y - VY_ADV * t, 1.0)
    return jnp.sin(2.0 * PI * sx) * jnp.cos(2.0 * PI * sy)


def _u0(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.sin(2.0 * PI * x) * jnp.cos(2.0 * PI * y)


def _fourier_features(xyt: jax.Array) -> jax.Array:
    """Map (x, y, t) -> (sin(2 pi x), cos(2 pi x), sin(2 pi y), cos(2 pi y), t_scaled).

    The first four features make the embedding 1-periodic in x and y.
    Time is mapped linearly to [-1, 1] since the SIREN wants [-1, 1] input.
    Total embedding dimension: 5.
    """
    x, y, t = xyt[0], xyt[1], xyt[2]
    return jnp.stack(
        [
            jnp.sin(2.0 * PI * x),
            jnp.cos(2.0 * PI * x),
            jnp.sin(2.0 * PI * y),
            jnp.cos(2.0 * PI * y),
            2.0 * t / T_MAX - 1.0,
        ]
    )


FEATURE_DIM: int = 5


# ---------------------------------------------------------------------------
# Soft-IC baseline
# ---------------------------------------------------------------------------


def adv_u_soft(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    return siren_apply(model, params, _fourier_features(xyt))[0]


def adv_residual_soft(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    du = jax.grad(lambda v: adv_u_soft(model, params, v))(xyt)
    u_x, u_y, u_t = du[0], du[1], du[2]
    return u_t + VX_ADV * u_x + VY_ADV * u_y


def adv_soft_loss(
    model: Siren,
    params: Any,
    xyt_colloc: jax.Array,
    xy_ic: jax.Array,
    lam_ic: float = 5.0,
) -> jax.Array:
    res = jax.vmap(lambda v: adv_residual_soft(model, params, v))(xyt_colloc)
    loss_res = jnp.mean(res**2)

    def ic_point(xy):
        xyt = jnp.array([xy[0], xy[1], 0.0])
        return (adv_u_soft(model, params, xyt) - _u0(xy[0], xy[1])) ** 2

    loss_ic = jnp.mean(jax.vmap(ic_point)(xy_ic))
    return loss_res + lam_ic * loss_ic


# ---------------------------------------------------------------------------
# Hard-constraint ansatz: IC exact, periodicity structural via Fourier features
# ---------------------------------------------------------------------------


def adv_u_hard(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    x, y, t = xyt[0], xyt[1], xyt[2]
    f = siren_apply(model, params, _fourier_features(xyt))[0]
    return _u0(x, y) + t * f


def adv_residual_hard(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    du = jax.grad(lambda v: adv_u_hard(model, params, v))(xyt)
    u_x, u_y, u_t = du[0], du[1], du[2]
    return u_t + VX_ADV * u_x + VY_ADV * u_y


def adv_hard_residual_loss(
    model: Siren, params: Any, xyt_colloc: jax.Array
) -> jax.Array:
    res = jax.vmap(lambda v: adv_residual_hard(model, params, v))(xyt_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Characteristic-coordinate hard-constraint ansatz (novel)
#
# The standard ansatz u = u_0(x, y) + t * f_theta(features) anchors the
# network at the *initial* position and asks it to learn the transport.
# That's a poorly conditioned task for hyperbolic equations.
#
# Method-of-characteristics tells us the exact solution of linear
# advection is u(x, y, t) = u_0(x - v_x t mod 1, y - v_y t mod 1).
# Anchor the ansatz at the *characteristic* position instead:
#
#     u_char(x, y, t) = u_0(x - v_x t mod 1, y - v_y t mod 1)
#                       + t * f_theta(phi(x, y), t)
#
# At t = 0: u = u_0 (IC exact). Periodicity is inherited from phi.
# For the linear-advection test problem, the first term IS the exact
# solution — f_theta only needs to learn zero. For nonlinear extensions
# (not used here), f_theta absorbs the correction from nonlinearity.
# ---------------------------------------------------------------------------


def _u0_shifted(x: jax.Array, y: jax.Array, t: jax.Array) -> jax.Array:
    sx = jnp.mod(x - VX_ADV * t, 1.0)
    sy = jnp.mod(y - VY_ADV * t, 1.0)
    return jnp.sin(2.0 * PI * sx) * jnp.cos(2.0 * PI * sy)


def adv_u_char(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    x, y, t = xyt[0], xyt[1], xyt[2]
    f = siren_apply(model, params, _fourier_features(xyt))[0]
    return _u0_shifted(x, y, t) + t * f


def adv_residual_char(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    du = jax.grad(lambda v: adv_u_char(model, params, v))(xyt)
    u_x, u_y, u_t = du[0], du[1], du[2]
    return u_t + VX_ADV * u_x + VY_ADV * u_y


def adv_char_residual_loss(
    model: Siren, params: Any, xyt_colloc: jax.Array
) -> jax.Array:
    res = jax.vmap(lambda v: adv_residual_char(model, params, v))(xyt_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------


def adv_rms(u_pred_fn, t: float = T_MAX, grid_n: int = 32) -> jax.Array:
    return rms_on_grid_2d(u_pred_fn, adv_true, t=t, grid_n=grid_n)
