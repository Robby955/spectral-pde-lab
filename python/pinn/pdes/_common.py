"""Shared helpers across PDE modules.

``rms_on_grid`` is the evaluation function for time-dependent scalar
PDEs (heat, advection). Schrödinger and Poisson import a slightly
different eval in their own modules.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp


def rms_on_grid_2d(
    u_pred_fn: Callable[[jax.Array], jax.Array],
    u_true_fn: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
    t: float,
    grid_n: int = 32,
) -> jax.Array:
    """Uniform-grid RMS on [0,1]^2 at fixed time t, for scalar PDEs.

    Parameters
    ----------
    u_pred_fn
        Callable that takes an ``(x, y, t)`` vector and returns ``u_pred``.
    u_true_fn
        Callable ``(x, y, t) -> u_true``, accepting JAX arrays.
    t
        Evaluation time.
    grid_n
        Per-axis grid resolution. Default 32 → 1024 points.
    """
    xs = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    ys = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    xx, yy = jnp.meshgrid(xs, ys)
    tt = jnp.full_like(xx, t)
    pts = jnp.stack([xx.flatten(), yy.flatten(), tt.flatten()], axis=-1)
    u_pred = jax.vmap(u_pred_fn)(pts)
    u_true = u_true_fn(pts[:, 0], pts[:, 1], pts[:, 2])
    return jnp.sqrt(jnp.mean((u_pred - u_true) ** 2))


def rms_on_grid_2d_static(
    u_pred_fn: Callable[[jax.Array], jax.Array],
    u_true_fn: Callable[[jax.Array, jax.Array], jax.Array],
    grid_n: int = 32,
) -> jax.Array:
    """Uniform-grid RMS on [0,1]^2 for static (elliptic) PDEs like Poisson."""
    xs = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    ys = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    xx, yy = jnp.meshgrid(xs, ys)
    pts = jnp.stack([xx.flatten(), yy.flatten()], axis=-1)
    u_pred = jax.vmap(u_pred_fn)(pts)
    u_true = u_true_fn(pts[:, 0], pts[:, 1])
    return jnp.sqrt(jnp.mean((u_pred - u_true) ** 2))
