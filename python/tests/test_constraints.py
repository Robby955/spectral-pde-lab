"""IC/BC-exactness tests for hard-constraint ansatz across all 4 PDEs.

These test the *architectural* property: regardless of network weights,
the hard ansatz should reproduce IC and BC with machine precision. If
any of these fail, the ansatz has a bug — not a training issue.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from pinn.networks import init_siren
from pinn.pdes import advection as adv
from pinn.pdes import heat
from pinn.pdes import poisson
from pinn.pdes import schrodinger as schr


# =============================================================================
# Heat: IC exact, zero-Dirichlet BC exact
# =============================================================================


def test_heat_hard_ic_exact():
    rng = random.PRNGKey(11)
    model, params = init_siren(rng, hidden=16, in_dim=3, out_dim=1)
    for x, y in ((0.25, 0.25), (0.5, 0.5), (0.1, 0.9)):
        u_pred = float(heat.heat_u_hard(model, params, jnp.array([x, y, 0.0])))
        u_true = float(heat.heat_true(jnp.array(x), jnp.array(y), jnp.array(0.0)))
        assert abs(u_pred - u_true) < 1e-6


def test_heat_hard_bc_exact():
    rng = random.PRNGKey(11)
    model, params = init_siren(rng, hidden=16, in_dim=3, out_dim=1)
    for t in (0.0, 0.1, 0.25):
        for (x, y) in ((0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0)):
            u = float(heat.heat_u_hard(model, params, jnp.array([x, y, t])))
            assert abs(u) < 1e-6


# =============================================================================
# Advection: IC exact, periodic BC structural (sin/cos features)
# =============================================================================


def test_adv_hard_ic_exact():
    rng = random.PRNGKey(22)
    model, params = init_siren(rng, hidden=16, in_dim=adv.FEATURE_DIM, out_dim=1)
    for x, y in ((0.3, 0.7), (0.5, 0.5), (0.1, 0.1)):
        u_pred = float(adv.adv_u_hard(model, params, jnp.array([x, y, 0.0])))
        u_true = float(adv.adv_true(jnp.array(x), jnp.array(y), jnp.array(0.0)))
        assert abs(u_pred - u_true) < 1e-6


def test_adv_hard_periodicity_exact():
    """u(0, y, t) must equal u(1, y, t) for any network parameters."""
    rng = random.PRNGKey(22)
    model, params = init_siren(rng, hidden=16, in_dim=adv.FEATURE_DIM, out_dim=1)
    for y, t in ((0.3, 0.15), (0.7, 0.25), (0.5, 0.1)):
        u0 = float(adv.adv_u_hard(model, params, jnp.array([0.0, y, t])))
        u1 = float(adv.adv_u_hard(model, params, jnp.array([1.0, y, t])))
        assert abs(u0 - u1) < 1e-6
    for x, t in ((0.3, 0.15), (0.7, 0.25), (0.5, 0.1)):
        u0 = float(adv.adv_u_hard(model, params, jnp.array([x, 0.0, t])))
        u1 = float(adv.adv_u_hard(model, params, jnp.array([x, 1.0, t])))
        assert abs(u0 - u1) < 1e-6


# =============================================================================
# Poisson: BC exact (static, no IC)
# =============================================================================


def test_poisson_hard_bc_exact():
    rng = random.PRNGKey(33)
    model, params = init_siren(rng, hidden=16, in_dim=2, out_dim=1)
    for (x, y) in ((0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0), (0.0, 0.0), (1.0, 1.0)):
        u = float(poisson.poisson_u_hard(model, params, jnp.array([x, y])))
        assert abs(u) < 1e-6


# =============================================================================
# Schrodinger: IC exact (uR = u_0, uI = 0), BC exact
# =============================================================================


def test_schr_hard_ic_exact():
    rng = random.PRNGKey(44)
    model, params = init_siren(rng, hidden=16, in_dim=3, out_dim=2)
    for x, y in ((0.3, 0.4), (0.5, 0.5), (0.7, 0.2)):
        u = schr.schr_u_hard(model, params, jnp.array([x, y, 0.0]))
        u0_true = float(schr.schr_true_re(jnp.array(x), jnp.array(y), jnp.array(0.0)))
        assert abs(float(u[0]) - u0_true) < 1e-6  # real part = IC
        assert abs(float(u[1])) < 1e-6             # imag part = 0


def test_schr_hard_bc_exact():
    rng = random.PRNGKey(44)
    model, params = init_siren(rng, hidden=16, in_dim=3, out_dim=2)
    for t in (0.0, 0.1, 0.25):
        for (x, y) in ((0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0)):
            u = schr.schr_u_hard(model, params, jnp.array([x, y, t]))
            assert abs(float(u[0])) < 1e-6
            assert abs(float(u[1])) < 1e-6


# =============================================================================
# Residuals finite at random init
# =============================================================================


@pytest.mark.parametrize("pde_name", ["heat", "advection", "poisson", "schrodinger"])
def test_hard_residual_finite_at_init(pde_name):
    if pde_name == "heat":
        rng = random.PRNGKey(101)
        model, params = init_siren(rng, hidden=16, in_dim=3, out_dim=1)
        r = float(heat.heat_residual_hard(model, params, jnp.array([0.4, 0.6, 0.1])))
    elif pde_name == "advection":
        rng = random.PRNGKey(102)
        model, params = init_siren(rng, hidden=16, in_dim=adv.FEATURE_DIM, out_dim=1)
        r = float(adv.adv_residual_hard(model, params, jnp.array([0.4, 0.6, 0.1])))
    elif pde_name == "poisson":
        rng = random.PRNGKey(103)
        model, params = init_siren(rng, hidden=16, in_dim=2, out_dim=1)
        r = float(poisson.poisson_residual_hard(model, params, jnp.array([0.4, 0.6])))
    else:  # schrodinger
        rng = random.PRNGKey(104)
        model, params = init_siren(rng, hidden=16, in_dim=3, out_dim=2)
        r_vec = schr.schr_residual_hard(model, params, jnp.array([0.4, 0.6, 0.1]))
        r = float(r_vec[0])
    assert np.isfinite(r)
