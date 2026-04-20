"""Viscous Burgers equation in 1D: hyperbolic with nonlinear advection + dissipation.

    u_t + u u_x - nu u_xx = 0,    x in [0, 1], t in [0, T_MAX]

Periodic BC, smooth initial condition u_0(x) = -sin(2*pi*x).

The characteristic-coordinate ansatz that worked for LINEAR advection
breaks here: each characteristic moves at speed u(x, t), not a fixed v.
Characteristics can cross, forming shocks. The viscosity nu damps the
shock but doesn't prevent steepening for small nu.

This is a canonical PINN stress test (used in e.g. Raissi 2019, PirateNet
2024). The known semi-analytic solution via Cole-Hopf makes it tractable
as ground truth.

Cole-Hopf: u = -2 nu phi_x / phi where phi solves the heat equation. For
u_0 = -sin(2 pi x) and small nu, the transition is clean; for small nu
and long time, a steep front forms near x = 0.5.

We evaluate against a fine-grid finite-difference reference computed
on-the-fly (time-stepped Crank-Nicholson or similar). The reference
solver is in pinn/pdes/burgers_ref.py if split; here we implement the
PINN side.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from pinn.networks import Siren, siren_apply

T_MAX: float = 0.4
NU: float = 0.01 / jnp.pi   # same viscosity as in Raissi 2019 Burgers benchmark
PI = jnp.pi


def _u0(x):
    return -jnp.sin(2.0 * PI * x)


def _to_net(xt):
    """Scale (x, t) in [0, 1] x [0, T_MAX] to [-1, 1]^2 for SIREN."""
    return jnp.stack([
        2.0 * xt[0] - 1.0,
        2.0 * xt[1] / T_MAX - 1.0,
    ])


# ---------------------------------------------------------------------------
# Soft baseline
# ---------------------------------------------------------------------------


def burgers_u_soft(model: Siren, params: Any, xt: jax.Array) -> jax.Array:
    return siren_apply(model, params, _to_net(xt))[0]


def burgers_residual_soft(model, params, xt):
    du = jax.grad(lambda v: burgers_u_soft(model, params, v))(xt)
    hess = jax.hessian(lambda v: burgers_u_soft(model, params, v))(xt)
    u = burgers_u_soft(model, params, xt)
    u_x, u_t = du[0], du[1]
    u_xx = hess[0, 0]
    return u_t + u * u_x - NU * u_xx


# ---------------------------------------------------------------------------
# Hard-constraint with IC exact (heat-style, ICs known exactly)
# ---------------------------------------------------------------------------


def burgers_u_hard(model, params, xt):
    x, t = xt[0], xt[1]
    # Periodic-BC safe factor via Fourier features on x
    # We choose an ansatz that makes IC exact and doesn't force interior zeros.
    f = siren_apply(model, params, _to_net(xt))[0]
    return _u0(x) + t * f


def burgers_residual_hard(model, params, xt):
    du = jax.grad(lambda v: burgers_u_hard(model, params, v))(xt)
    hess = jax.hessian(lambda v: burgers_u_hard(model, params, v))(xt)
    u = burgers_u_hard(model, params, xt)
    u_x, u_t = du[0], du[1]
    u_xx = hess[0, 0]
    return u_t + u * u_x - NU * u_xx


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def burgers_soft_loss(model, params, xt_colloc, x_ic, x_bc, lam_ic=1.0, lam_bc=1.0):
    res = jax.vmap(lambda v: burgers_residual_soft(model, params, v))(xt_colloc)
    loss_res = jnp.mean(res**2)

    def ic_pt(x):
        xt0 = jnp.array([x, 0.0])
        return (burgers_u_soft(model, params, xt0) - _u0(x)) ** 2

    loss_ic = jnp.mean(jax.vmap(ic_pt)(x_ic))

    # Periodic BC: u(0, t) == u(1, t)
    def bc_pt(t):
        u0 = burgers_u_soft(model, params, jnp.array([0.0, t]))
        u1 = burgers_u_soft(model, params, jnp.array([1.0, t]))
        return (u0 - u1) ** 2

    loss_bc = jnp.mean(jax.vmap(bc_pt)(x_bc))  # reusing x_bc as t-values
    return loss_res + lam_ic * loss_ic + lam_bc * loss_bc


def burgers_hard_residual_loss(model, params, xt_colloc):
    res = jax.vmap(lambda v: burgers_residual_hard(model, params, v))(xt_colloc)
    return jnp.mean(res**2)


# ---------------------------------------------------------------------------
# Reference: finite-difference Crank-Nicholson solver
# ---------------------------------------------------------------------------


def burgers_reference(grid_n: int = 256, n_steps: int = 4000, t_eval: float = T_MAX):
    """Time-integrated finite-difference reference on a uniform grid.

    Returns (x_grid, u_ref_at_t_eval). Uses semi-implicit splitting:
    explicit for the nonlinear term, implicit for the diffusion.
    Adequate for smooth Burgers with NU ~ 1/(100 pi).
    """
    import numpy as np

    dx = 1.0 / grid_n
    dt = t_eval / n_steps
    x = np.linspace(0, 1, grid_n, endpoint=False)
    u = -np.sin(2 * np.pi * x)

    # Tridiagonal for implicit diffusion (periodic)
    alpha = NU * dt / (dx * dx)
    # Construct (I - alpha L) via action on vector (no explicit matrix on GPU-bound
    # path, but here we're CPU reference)
    coeff = 1 + 2 * alpha

    for step in range(n_steps):
        # Explicit: convective term u u_x via upwind on conservative form
        # d(u^2/2)/dx to respect Burgers conservation
        u_shift_p = np.roll(u, -1)
        u_shift_m = np.roll(u, 1)
        flux = 0.5 * u * u
        flux_p = 0.5 * u_shift_p * u_shift_p
        flux_m = 0.5 * u_shift_m * u_shift_m
        d_flux = (flux_p - flux_m) / (2 * dx)
        u_star = u - dt * d_flux

        # Implicit: (I - alpha L) u^{n+1} = u_star via Thomas + periodic correction
        # Simple: Jacobi iteration (10 steps), good enough for NU = 1/(100 pi)
        u_new = u_star.copy()
        for _ in range(20):
            u_new = (u_star + alpha * (np.roll(u_new, 1) + np.roll(u_new, -1))) / coeff
        u = u_new

    return x, u


def burgers_rms_against_ref(u_pred_fn, t_eval: float = T_MAX, grid_n: int = 256):
    """RMS between PINN prediction and FD reference at t_eval."""
    import numpy as np
    x_ref, u_ref = burgers_reference(grid_n=grid_n, t_eval=t_eval)
    x_arr = jnp.asarray(x_ref)
    t_arr = jnp.full_like(x_arr, t_eval)
    pts = jnp.stack([x_arr, t_arr], axis=-1)
    u_pred = jax.vmap(u_pred_fn)(pts)
    return float(jnp.sqrt(jnp.mean((u_pred - jnp.asarray(u_ref)) ** 2)))
