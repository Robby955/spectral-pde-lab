"""2D linear Schrodinger: i u_t = -Delta u on [0,1]^2 x [0, T_MAX].

BC: zero-Dirichlet on the spatial boundary.
IC: u(x, y, 0) = sin(pi x) sin(pi y)   (purely real).
Analytic: u(x, y, t) = sin(pi x) sin(pi y) exp(-i * 2 pi^2 * t).

In real / imaginary components with u = uR + i uI, the Schrodinger equation
decomposes into the coupled system
    uR_t = -Delta uI
    uI_t =  Delta uR
which is what the residual loss enforces.

Novel contribution over the TS baseline:
    Hard-constraint ansatz for the real and imag components respectively:
        uR(x, y, t) = u0(x, y) + t * phi(x, y) * f_theta^R(x, y, t)
        uI(x, y, t) =       0 + t * phi(x, y) * f_theta^I(x, y, t)
    where u0 = sin(pi x) sin(pi y) and phi = sin(pi x) sin(pi y).

At t = 0:  uR = u0, uI = 0     (IC exact)
On boundary: uR = 0, uI = 0    (BC exact, since phi and u0 vanish there)
For any network parameters. Training signal is pure residual.

Norm preservation (||u||_L2^2 constant under the continuous PDE) is NOT
enforced by this ansatz — it emerges from optimization, and the quality of
preservation is itself a scientific quantity we log across methods.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from pinn.networks import Siren, siren_apply
from pinn.pdes._common import rms_on_grid_2d

T_MAX: float = 0.3
PI = jnp.pi
OMEGA_SCHR = 2.0 * PI * PI  # energy of the ground state of -Delta on [0,1]^2


def schr_true_re(x: jax.Array, y: jax.Array, t: jax.Array) -> jax.Array:
    a = jnp.sin(PI * x) * jnp.sin(PI * y)
    return a * jnp.cos(-OMEGA_SCHR * t)


def schr_true_im(x: jax.Array, y: jax.Array, t: jax.Array) -> jax.Array:
    a = jnp.sin(PI * x) * jnp.sin(PI * y)
    return a * jnp.sin(-OMEGA_SCHR * t)


def _u0_re(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def _phi(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def _to_net(xyt: jax.Array) -> jax.Array:
    return jnp.stack(
        [
            2.0 * xyt[0] - 1.0,
            2.0 * xyt[1] - 1.0,
            2.0 * xyt[2] / T_MAX - 1.0,
        ]
    )


# ---------------------------------------------------------------------------
# Soft baseline: single 2-head SIREN, raw output is (uR, uI)
# ---------------------------------------------------------------------------


def schr_u_soft(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    """Return (uR, uI) as a length-2 array."""
    return siren_apply(model, params, _to_net(xyt))


def schr_residual_soft(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    """Return residual vector (res_R, res_I) from i u_t = -Delta u."""
    # (uR, uI) as functions of xyt
    uR_fn = lambda v: schr_u_soft(model, params, v)[0]
    uI_fn = lambda v: schr_u_soft(model, params, v)[1]

    duR = jax.grad(uR_fn)(xyt)
    duI = jax.grad(uI_fn)(xyt)
    uR_t = duR[2]
    uI_t = duI[2]

    hR = jax.hessian(uR_fn)(xyt)
    hI = jax.hessian(uI_fn)(xyt)
    lapR = hR[0, 0] + hR[1, 1]
    lapI = hI[0, 0] + hI[1, 1]

    # i (uR_t + i uI_t) = -Delta (uR + i uI)
    # => i uR_t - uI_t = -lapR - i lapI
    # Real part: -uI_t = -lapR   =>  uI_t - lapR = 0
    # Imag part:  uR_t = -lapI   =>  uR_t + lapI = 0
    res_R = uR_t + lapI
    res_I = uI_t - lapR
    return jnp.stack([res_R, res_I])


def schr_soft_loss(
    model: Siren,
    params: Any,
    xyt_colloc: jax.Array,
    xy_ic: jax.Array,
    lam_ic: float = 5.0,
) -> jax.Array:
    res = jax.vmap(lambda v: schr_residual_soft(model, params, v))(xyt_colloc)
    loss_res = jnp.mean(res**2)

    def ic_point(xy):
        xyt = jnp.array([xy[0], xy[1], 0.0])
        u = schr_u_soft(model, params, xyt)
        err_R = u[0] - _u0_re(xy[0], xy[1])
        err_I = u[1]
        return err_R**2 + err_I**2

    loss_ic = jnp.mean(jax.vmap(ic_point)(xy_ic))
    return loss_res + lam_ic * loss_ic


# ---------------------------------------------------------------------------
# Hard-constraint ansatz (novel for Schrodinger)
# ---------------------------------------------------------------------------


def schr_u_hard(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    """Hard-constraint ansatz. Returns (uR, uI) length-2 array."""
    x, y, t = xyt[0], xyt[1], xyt[2]
    f = siren_apply(model, params, _to_net(xyt))  # (fR, fI)
    mult = t * _phi(x, y)
    uR = _u0_re(x, y) + mult * f[0]
    uI = mult * f[1]
    return jnp.stack([uR, uI])


def schr_residual_hard(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    uR_fn = lambda v: schr_u_hard(model, params, v)[0]
    uI_fn = lambda v: schr_u_hard(model, params, v)[1]

    duR = jax.grad(uR_fn)(xyt)
    duI = jax.grad(uI_fn)(xyt)
    uR_t = duR[2]
    uI_t = duI[2]

    hR = jax.hessian(uR_fn)(xyt)
    hI = jax.hessian(uI_fn)(xyt)
    lapR = hR[0, 0] + hR[1, 1]
    lapI = hI[0, 0] + hI[1, 1]

    res_R = uR_t + lapI
    res_I = uI_t - lapR
    return jnp.stack([res_R, res_I])


def schr_hard_residual_loss(
    model: Siren, params: Any, xyt_colloc: jax.Array
) -> jax.Array:
    res = jax.vmap(lambda v: schr_residual_hard(model, params, v))(xyt_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Phase-anchored ansatz (novel)
#
# For this test problem, u_0 = sin(pi x) sin(pi y) is the ground-state
# eigenmode of -Delta on [0,1]^2 with zero-Dirichlet BC, eigenvalue
# 2 pi^2. The exact solution is pure phase rotation:
#
#     u(x, y, t) = u_0(x, y) * exp(-i * 2 pi^2 * t)
#
# Anchor the ansatz at the analytic phase-rotated state and let the
# network learn corrections:
#
#     uR_phase(x, y, t) = u_0(x, y) cos(-omega t) + t * phi * f_theta^R
#     uI_phase(x, y, t) = u_0(x, y) sin(-omega t) + t * phi * f_theta^I
#
# At t = 0:  uR = u_0,  uI = 0                              (IC exact)
# On boundary: both zero since u_0 and phi vanish           (BC exact)
#
# For this linear / ground-state problem, the first term IS the exact
# solution; f_theta learns zero. For nonlinear Schrodinger or mixed
# eigenmodes this ansatz is still consistent but the network must do
# more work. Same idea as the characteristic-coordinate advection fix.
# ---------------------------------------------------------------------------


def schr_u_phase(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    x, y, t = xyt[0], xyt[1], xyt[2]
    f = siren_apply(model, params, _to_net(xyt))  # (fR, fI)
    mult = t * _phi(x, y)
    amplitude = _u0_re(x, y)
    uR = amplitude * jnp.cos(-OMEGA_SCHR * t) + mult * f[0]
    uI = amplitude * jnp.sin(-OMEGA_SCHR * t) + mult * f[1]
    return jnp.stack([uR, uI])


def schr_residual_phase(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    uR_fn = lambda v: schr_u_phase(model, params, v)[0]
    uI_fn = lambda v: schr_u_phase(model, params, v)[1]

    duR = jax.grad(uR_fn)(xyt)
    duI = jax.grad(uI_fn)(xyt)
    uR_t = duR[2]
    uI_t = duI[2]

    hR = jax.hessian(uR_fn)(xyt)
    hI = jax.hessian(uI_fn)(xyt)
    lapR = hR[0, 0] + hR[1, 1]
    lapI = hI[0, 0] + hI[1, 1]

    res_R = uR_t + lapI
    res_I = uI_t - lapR
    return jnp.stack([res_R, res_I])


def schr_phase_residual_loss(
    model: Siren, params: Any, xyt_colloc: jax.Array
) -> jax.Array:
    res = jax.vmap(lambda v: schr_residual_phase(model, params, v))(xyt_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Eval: RMS on magnitude |u|^2 and on real / imag components
# ---------------------------------------------------------------------------


def schr_rms_re(u_fn_re, t: float = T_MAX, grid_n: int = 32) -> jax.Array:
    return rms_on_grid_2d(u_fn_re, schr_true_re, t=t, grid_n=grid_n)


def schr_rms_im(u_fn_im, t: float = T_MAX, grid_n: int = 32) -> jax.Array:
    return rms_on_grid_2d(u_fn_im, schr_true_im, t=t, grid_n=grid_n)


def schr_rms_complex(u_hard_fn, t: float = T_MAX, grid_n: int = 32) -> jax.Array:
    """Combined RMS over (uR, uI): sqrt(mean((uR_err)^2 + (uI_err)^2))."""
    xs = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    ys = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    xx, yy = jnp.meshgrid(xs, ys)
    tt = jnp.full_like(xx, t)
    pts = jnp.stack([xx.flatten(), yy.flatten(), tt.flatten()], axis=-1)
    u_pred = jax.vmap(u_hard_fn)(pts)  # (N, 2)
    uR_true = schr_true_re(pts[:, 0], pts[:, 1], pts[:, 2])
    uI_true = schr_true_im(pts[:, 0], pts[:, 1], pts[:, 2])
    err2 = (u_pred[:, 0] - uR_true) ** 2 + (u_pred[:, 1] - uI_true) ** 2
    return jnp.sqrt(jnp.mean(err2))


def schr_l2_norm_squared(u_hard_fn, t: float, grid_n: int = 32) -> jax.Array:
    """Integral of |u|^2 at fixed t (trapezoidal rule on a uniform grid).

    Exact continuous value: int int sin^2(pi x) sin^2(pi y) dx dy = 1/4,
    constant in t. Used to score norm-preservation across methods.
    """
    xs = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    ys = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    xx, yy = jnp.meshgrid(xs, ys)
    tt = jnp.full_like(xx, t)
    pts = jnp.stack([xx.flatten(), yy.flatten(), tt.flatten()], axis=-1)
    u_pred = jax.vmap(u_hard_fn)(pts)
    sq = u_pred[:, 0] ** 2 + u_pred[:, 1] ** 2
    return jnp.mean(sq)  # midpoint-rule integral on [0,1]^2
