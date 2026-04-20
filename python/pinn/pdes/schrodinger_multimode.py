"""Multi-eigenmode Schrodinger: phase ansatz for general initial conditions.

Extends the single-mode phase-anchored ansatz (see ``schrodinger.py``)
to initial conditions that are sums of eigenmodes.

Background. The separable eigenmodes of ``-Delta`` on ``[0, 1]^2`` with
zero-Dirichlet BC are

    phi_{n,m}(x, y) = sin(n pi x) sin(m pi y)
    eigenvalue      = (n^2 + m^2) pi^2 = omega_{n,m}

Any initial condition that is a finite sum ``u_0 = sum_k c_k phi_{n_k,m_k}``
evolves under Schrodinger as

    u(x, y, t) = sum_k c_k phi_{n_k,m_k}(x, y) exp(-i omega_{n_k,m_k} t)

Each mode rotates at its own frequency. The single-mode phase ansatz
only gets the ground state right; on a 2-mode IC it fails by design
(wrong phase velocity for the non-ground mode).

The multi-mode phase ansatz baked into architecture:

    uR(x,y,t) = sum_k c_k phi_k cos(-omega_k t) + t * chi(x,y) * fR
    uI(x,y,t) = sum_k c_k phi_k sin(-omega_k t) + t * chi(x,y) * fI

where ``chi(x, y) = sin(pi x) sin(pi y)`` vanishes on the boundary, so
BC holds by construction. At t=0, uR = sum c_k phi_k = u_0 (IC exact);
uI = 0. The network learns corrections; for linear Schrodinger with
this IC, it drives to zero and the analytic solution is reached.
"""

from __future__ import annotations

from typing import Any, Sequence

import jax
import jax.numpy as jnp

from pinn.networks import Siren, siren_apply
from pinn.pdes._common import rms_on_grid_2d

T_MAX: float = 0.3
PI = jnp.pi

# (n, m, amplitude) tuples. Default ground state only.
Mode = tuple[int, int, float]
GROUND_STATE: Sequence[Mode] = ((1, 1, 1.0),)
# Two-mode test case used in the comparison scripts: ground + (2,2) mode.
TWO_MODE: Sequence[Mode] = ((1, 1, 1.0), (2, 2, 0.5))


def _omega(n: int, m: int) -> float:
    return (n * n + m * m) * float(PI) ** 2


def multimode_true_re(modes: Sequence[Mode]):
    """Build a closure ``(x, y, t) -> Re u`` for a given mode list."""

    def _fn(x, y, t):
        out = jnp.zeros_like(x)
        for n, m, c in modes:
            omega = _omega(n, m)
            phi_nm = jnp.sin(n * PI * x) * jnp.sin(m * PI * y)
            out = out + c * phi_nm * jnp.cos(-omega * t)
        return out

    return _fn


def multimode_true_im(modes: Sequence[Mode]):
    def _fn(x, y, t):
        out = jnp.zeros_like(x)
        for n, m, c in modes:
            omega = _omega(n, m)
            phi_nm = jnp.sin(n * PI * x) * jnp.sin(m * PI * y)
            out = out + c * phi_nm * jnp.sin(-omega * t)
        return out

    return _fn


def multimode_u0(modes: Sequence[Mode]):
    def _fn(x, y):
        out = jnp.zeros_like(x)
        for n, m, c in modes:
            out = out + c * jnp.sin(n * PI * x) * jnp.sin(m * PI * y)
        return out

    return _fn


def _chi(x: jax.Array, y: jax.Array) -> jax.Array:
    """Zero-Dirichlet BC factor. Ground-mode, not mode-specific."""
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
# Single-mode-phase ansatz on multi-mode IC (expected to fail partially)
# ---------------------------------------------------------------------------


def make_single_mode_phase_ansatz(modes: Sequence[Mode]):
    """Ansatz anchored at ONLY the first mode's phase. Deliberately wrong
    for superpositions — used to show why the multi-mode fix is needed."""
    n0, m0, c0 = modes[0]
    omega0 = _omega(n0, m0)
    u0_fn = multimode_u0(modes)

    def u_single(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
        x, y, t = xyt[0], xyt[1], xyt[2]
        f = siren_apply(model, params, _to_net(xyt))
        mult = t * _chi(x, y)
        amplitude = u0_fn(x, y)  # full IC amplitude, but only one phase
        uR = amplitude * jnp.cos(-omega0 * t) + mult * f[0]
        uI = amplitude * jnp.sin(-omega0 * t) + mult * f[1]
        return jnp.stack([uR, uI])

    return u_single


# ---------------------------------------------------------------------------
# Multi-mode phase ansatz (the novel contribution)
# ---------------------------------------------------------------------------


def make_multimode_phase_ansatz(modes: Sequence[Mode]):
    def u_multi(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
        x, y, t = xyt[0], xyt[1], xyt[2]
        f = siren_apply(model, params, _to_net(xyt))
        mult = t * _chi(x, y)
        uR = jnp.zeros(())
        uI = jnp.zeros(())
        for n, m, c in modes:
            omega = _omega(n, m)
            phi_nm = jnp.sin(n * PI * x) * jnp.sin(m * PI * y)
            uR = uR + c * phi_nm * jnp.cos(-omega * t)
            uI = uI + c * phi_nm * jnp.sin(-omega * t)
        uR = uR + mult * f[0]
        uI = uI + mult * f[1]
        return jnp.stack([uR, uI])

    return u_multi


# ---------------------------------------------------------------------------
# Residual (same structure as single-mode case)
# ---------------------------------------------------------------------------


def make_residual(u_fn):
    """``u_fn(xyt) -> (uR, uI)``. Returns a residual fn."""

    def residual(model: Siren, params: Any, xyt: jax.Array) -> jax.Array:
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
        res_R = uR_t + lapI
        res_I = uI_t - lapR
        return jnp.stack([res_R, res_I])

    return residual


def make_residual_loss(u_fn):
    res_fn = make_residual(u_fn)

    def _loss(model: Siren, params: Any, xyt_colloc: jax.Array) -> jax.Array:
        res = jax.vmap(lambda v: res_fn(model, params, v))(xyt_colloc)
        return jnp.mean(res**2)

    return _loss


# ---------------------------------------------------------------------------
# Eval: complex RMS against multi-mode truth
# ---------------------------------------------------------------------------


def make_rms(u_fn, model: Siren, modes: Sequence[Mode],
             t: float = T_MAX, grid_n: int = 32):
    """Return ``params -> rms``. Model is baked in via closure so jit
    doesn't see it as a traced argument.
    """
    true_re = multimode_true_re(modes)
    true_im = multimode_true_im(modes)

    def _rms(params: Any) -> jax.Array:
        xs = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
        ys = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
        xx, yy = jnp.meshgrid(xs, ys)
        tt = jnp.full_like(xx, t)
        pts = jnp.stack([xx.flatten(), yy.flatten(), tt.flatten()], axis=-1)
        u_pred = jax.vmap(lambda v: u_fn(model, params, v))(pts)
        uR_true = true_re(pts[:, 0], pts[:, 1], pts[:, 2])
        uI_true = true_im(pts[:, 0], pts[:, 1], pts[:, 2])
        err2 = (u_pred[:, 0] - uR_true) ** 2 + (u_pred[:, 1] - uI_true) ** 2
        return jnp.sqrt(jnp.mean(err2))

    return _rms
