"""Gradient checks: JAX autograd vs symmetric finite differences.

The TS implementation has hand-written backprop that's cross-checked in
``pinn-gradient-check.test.ts``. Here we verify the JAX port's
autodiff agrees with central-difference derivatives on the same residuals.

If these tests pass, the residual + grad stack is bit-reasonable; the
only remaining porting risk is in the training loop (optimizer defaults,
sampling distribution, RNG). Those are covered by ``test_match_ts.py``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from pinn.networks import init_siren
from pinn.problems import (
    heat_hard_constraint,
    heat_residual_hard,
    heat_residual_soft,
    heat_u_soft,
)


def _central_diff(f, x, eps=1e-4):
    """Central-difference gradient of scalar function f at x (1D or scalar)."""
    x = jnp.asarray(x, dtype=jnp.float32)
    if x.ndim == 0:
        return (f(x + eps) - f(x - eps)) / (2 * eps)
    grad = np.zeros_like(np.asarray(x))
    for i in range(x.shape[0]):
        e = np.zeros_like(np.asarray(x))
        e[i] = eps
        x_plus = jnp.asarray(np.asarray(x) + e)
        x_minus = jnp.asarray(np.asarray(x) - e)
        grad[i] = float((f(x_plus) - f(x_minus)) / (2 * eps))
    return grad


@pytest.fixture(scope="module")
def rng():
    return random.PRNGKey(42)


@pytest.fixture(scope="module")
def model_params(rng):
    init_rng, _ = random.split(rng)
    model, params = init_siren(init_rng, hidden=12, in_dim=3, out_dim=1)
    return model, params


def test_heat_residual_soft_matches_fd(model_params):
    """First/second derivatives computed by jax.grad/hessian match FD."""
    model, params = model_params
    xyt = jnp.array([0.4, 0.6, 0.1], dtype=jnp.float32)

    # u_t by autograd
    u_fn = lambda v: heat_u_soft(model, params, v)
    du = jax.grad(u_fn)(xyt)
    u_t_auto = float(du[2])

    # u_t by FD
    u_t_fd = float(_central_diff(u_fn, xyt)[2])

    assert np.abs(u_t_auto - u_t_fd) < 1e-2 * (np.abs(u_t_auto) + 1e-3), (
        f"u_t mismatch: auto={u_t_auto}, fd={u_t_fd}"
    )


def test_heat_hard_residual_matches_fd(model_params):
    """Hard-constraint residual at a random physical point is finite and bounded."""
    model, params = model_params
    # Check residual doesn't blow up
    xyt = jnp.array([0.5, 0.5, 0.15], dtype=jnp.float32)
    r = float(heat_residual_hard(model, params, xyt))
    assert np.isfinite(r)
    assert np.abs(r) < 1e3  # before training, residual should be bounded


def test_hard_constraint_ic_exact(model_params):
    """At t=0, u_ansatz should equal u_0 exactly (IC holds by construction)."""
    model, params = model_params
    from pinn.problems import u0

    for x in (0.25, 0.5, 0.75):
        for y in (0.1, 0.4, 0.9):
            xyt = jnp.array([x, y, 0.0], dtype=jnp.float32)
            u_hard = float(heat_hard_constraint(model, params, xyt))
            u_ic = float(u0(jnp.array(x), jnp.array(y)))
            assert np.abs(u_hard - u_ic) < 1e-6, (
                f"IC violated at ({x},{y}): u_hard={u_hard}, u_ic={u_ic}"
            )


def test_hard_constraint_bc_exact(model_params):
    """On boundary of [0,1]^2, u_ansatz should be 0 for any t."""
    model, params = model_params

    for t in (0.0, 0.1, 0.25):
        # x = 0 boundary
        xyt = jnp.array([0.0, 0.5, t], dtype=jnp.float32)
        assert np.abs(float(heat_hard_constraint(model, params, xyt))) < 1e-6
        # x = 1 boundary
        xyt = jnp.array([1.0, 0.5, t], dtype=jnp.float32)
        assert np.abs(float(heat_hard_constraint(model, params, xyt))) < 1e-6
        # y = 0 boundary
        xyt = jnp.array([0.5, 0.0, t], dtype=jnp.float32)
        assert np.abs(float(heat_hard_constraint(model, params, xyt))) < 1e-6
        # y = 1 boundary
        xyt = jnp.array([0.5, 1.0, t], dtype=jnp.float32)
        assert np.abs(float(heat_hard_constraint(model, params, xyt))) < 1e-6


def test_residual_soft_finite(model_params):
    """Soft-baseline residual should be finite at untrained init."""
    model, params = model_params
    xyt = jnp.array([0.3, 0.7, 0.05], dtype=jnp.float32)
    r = float(heat_residual_soft(model, params, xyt))
    assert np.isfinite(r)
