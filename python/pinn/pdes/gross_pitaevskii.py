"""Gross-Pitaevskii equation: nonlinear Schrödinger with cubic self-interaction.

    i u_t = -Delta u + g |u|^2 u         on [0, 1]^2 x [0, T_MAX]

The cubic term `g |u|^2 u` models mean-field interactions in a Bose-
Einstein condensate (Pitaevskii 1961, Gross 1961). It makes the equation
genuinely nonlinear: phase and amplitude couple, and the eigenmode
decomposition of the linear Schrödinger no longer gives the exact
solution.

Zero-Dirichlet BC. For small `g`, the ground-state IC
    u_0 = sin(pi x) sin(pi y)
evolves approximately as the linear phase rotation plus a nonlinearity-
driven correction that the network has to absorb.

Test problem is deliberately weak nonlinearity (g = 1.0 and u_0 of order
1) so the linear phase ansatz is a good starting point; otherwise the
ansatz offers no advantage over soft training and the comparison is
uninteresting.

No closed-form exact solution exists in 2D for arbitrary g. We evaluate
against the linear reference (g = 0) at final time; the residual error
captures the nonlinear deviation plus any PINN approximation error. A
clean reference would be a high-order spectral solver run to convergence
— left as follow-up.

Real / imag split of the residual (i u_t + Delta u - g(u_r^2+u_i^2)u = 0):
    R_R = u_{r,t} + Delta u_i - g (u_r^2 + u_i^2) u_i
    R_I = u_{i,t} - Delta u_r + g (u_r^2 + u_i^2) u_r
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from pinn.networks import Siren, siren_apply

T_MAX: float = 0.3
PI = jnp.pi
OMEGA_GROUND = 2.0 * PI * PI
G_COUPLING: float = 1.0   # dimensionless nonlinearity strength


def _u0_re(x, y):
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def _phi(x, y):
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def _to_net(xyt):
    return jnp.stack([
        2.0 * xyt[0] - 1.0,
        2.0 * xyt[1] - 1.0,
        2.0 * xyt[2] / T_MAX - 1.0,
    ])


# ---------------------------------------------------------------------------
# Linear reference at final time (for eval; not exact for g > 0)
# ---------------------------------------------------------------------------


def gp_linear_ref_re(x, y, t):
    return _u0_re(x, y) * jnp.cos(-OMEGA_GROUND * t)


def gp_linear_ref_im(x, y, t):
    return _u0_re(x, y) * jnp.sin(-OMEGA_GROUND * t)


# ---------------------------------------------------------------------------
# Soft baseline (2-head SIREN, no ansatz)
# ---------------------------------------------------------------------------


def gp_u_soft(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    return siren_apply(model, params, _to_net(xyt))


# ---------------------------------------------------------------------------
# Heat-style hard (IC exact, no phase info)
# ---------------------------------------------------------------------------


def gp_u_hard(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    x, y, t = xyt[0], xyt[1], xyt[2]
    f = siren_apply(model, params, _to_net(xyt))
    mult = t * _phi(x, y)
    uR = _u0_re(x, y) + mult * f[0]
    uI = mult * f[1]
    return jnp.stack([uR, uI])


# ---------------------------------------------------------------------------
# Phase-anchored (linear reference as backbone, network learns nonlinear residual)
# ---------------------------------------------------------------------------


def gp_u_phase(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
    x, y, t = xyt[0], xyt[1], xyt[2]
    f = siren_apply(model, params, _to_net(xyt))
    mult = t * _phi(x, y)
    amp = _u0_re(x, y)
    uR = amp * jnp.cos(-OMEGA_GROUND * t) + mult * f[0]
    uI = amp * jnp.sin(-OMEGA_GROUND * t) + mult * f[1]
    return jnp.stack([uR, uI])


# ---------------------------------------------------------------------------
# Residual (nonlinear)
# ---------------------------------------------------------------------------


def _residual(u_fn, model, params, xyt):
    uR_fn = lambda v: u_fn(model, params, v)[0]
    uI_fn = lambda v: u_fn(model, params, v)[1]
    duR = jax.grad(uR_fn)(xyt)
    duI = jax.grad(uI_fn)(xyt)
    hR = jax.hessian(uR_fn)(xyt)
    hI = jax.hessian(uI_fn)(xyt)
    uR_t = duR[2]
    uI_t = duI[2]
    lapR = hR[0, 0] + hR[1, 1]
    lapI = hI[0, 0] + hI[1, 1]
    uR = uR_fn(xyt)
    uI = uI_fn(xyt)
    mag2 = uR * uR + uI * uI
    # i u_t + Delta u - g mag2 u = 0  => split R/I:
    # Real: u_{r,t} + lapI - g mag2 uI = 0     => R_R = u_{r,t} + lapI - g mag2 uI
    # Wait, correct derivation. i u_t = -Delta u + g mag2 u
    #   i(u_{r,t} + i u_{i,t}) = -lap(u_r + i u_i) + g mag2 (u_r + i u_i)
    #   i u_{r,t} - u_{i,t} = -lapR - i lapI + g mag2 u_r + i g mag2 u_i
    # Real: -u_{i,t} = -lapR + g mag2 u_r  =>  u_{i,t} - lapR + g mag2 u_r = 0
    # Imag: u_{r,t} = -lapI + g mag2 u_i   =>  u_{r,t} + lapI - g mag2 u_i = 0
    R_R = uR_t + lapI - G_COUPLING * mag2 * uI
    R_I = uI_t - lapR + G_COUPLING * mag2 * uR
    return jnp.stack([R_R, R_I])


def gp_residual_soft(model, params, xyt):
    return _residual(gp_u_soft, model, params, xyt)


def gp_residual_hard(model, params, xyt):
    return _residual(gp_u_hard, model, params, xyt)


def gp_residual_phase(model, params, xyt):
    return _residual(gp_u_phase, model, params, xyt)


def gp_soft_loss(model, params, xyt_colloc, xy_ic, lam_ic=5.0):
    res = jax.vmap(lambda v: gp_residual_soft(model, params, v))(xyt_colloc)
    loss_res = jnp.mean(res**2)

    def ic_pt(xy):
        xyt0 = jnp.array([xy[0], xy[1], 0.0])
        u = gp_u_soft(model, params, xyt0)
        err_R = u[0] - _u0_re(xy[0], xy[1])
        err_I = u[1]
        return err_R**2 + err_I**2

    loss_ic = jnp.mean(jax.vmap(ic_pt)(xy_ic))
    return loss_res + lam_ic * loss_ic


def gp_hard_residual_loss(model, params, xyt_colloc):
    res = jax.vmap(lambda v: gp_residual_hard(model, params, v))(xyt_colloc)
    return jnp.mean(res**2)


def gp_phase_residual_loss(model, params, xyt_colloc):
    res = jax.vmap(lambda v: gp_residual_phase(model, params, v))(xyt_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Eval: compare to linear reference (captures phase accuracy; nonlinear
# term's effect shows up as a small deviation at final time)
# ---------------------------------------------------------------------------


def gp_rms_vs_linear(u_fn_factory, t: float = T_MAX, grid_n: int = 32):
    """Returns a callable (model, params) -> RMS-against-linear-reference."""
    def _rms(model, params):
        xs = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
        ys = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
        xx, yy = jnp.meshgrid(xs, ys)
        tt = jnp.full_like(xx, t)
        pts = jnp.stack([xx.flatten(), yy.flatten(), tt.flatten()], axis=-1)
        u_pred = jax.vmap(lambda v: u_fn_factory(model, params, v))(pts)
        uR_ref = gp_linear_ref_re(pts[:, 0], pts[:, 1], pts[:, 2])
        uI_ref = gp_linear_ref_im(pts[:, 0], pts[:, 1], pts[:, 2])
        err2 = (u_pred[:, 0] - uR_ref) ** 2 + (u_pred[:, 1] - uI_ref) ** 2
        return jnp.sqrt(jnp.mean(err2))
    return _rms
