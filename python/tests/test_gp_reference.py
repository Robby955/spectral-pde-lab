"""Tests for the GP Strang-split spectral reference solver.

The PINN results we publish for Gross-Pitaevskii depend on this solver
being correct (69× vs 4× gain argument). These tests verify two things:

  1. At g = 0 (no nonlinearity), the solver must reproduce the linear
     Schrödinger analytic solution to machine precision.

  2. At g > 0, norm ||u||_{L^2}^2 must be conserved by the PDE itself
     and hence by the Strang-split time integrator (up to 2nd-order
     dt error).
"""

from __future__ import annotations

import numpy as np
import pytest

from pinn.pdes.gp_reference import gp_reference_solve


def test_gp_ref_matches_linear_analytic_at_g_zero():
    """At g=0, GP reduces to i u_t = -Delta u. Ground-state analytic:
    u(x, y, t) = sin(pi x) sin(pi y) exp(-i * 2 pi^2 * t)."""
    t_eval = 0.3
    grid_n = 64
    n_steps = 2000

    xs, ys, u = gp_reference_solve(
        g=0.0, t_eval=t_eval, grid_n=grid_n, n_steps=n_steps
    )
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    omega = 2.0 * np.pi * np.pi
    analytic_re = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.cos(-omega * t_eval)
    analytic_im = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(-omega * t_eval)

    rms = float(
        np.sqrt(np.mean((u.real - analytic_re) ** 2 + (u.imag - analytic_im) ** 2))
    )

    # At float64 + spectral accuracy, expect near machine roundoff.
    assert rms < 1e-10, f"g=0 solver deviates from linear analytic: RMS {rms:.2e}"


@pytest.mark.parametrize("g", [0.1, 1.0, 2.0])
def test_gp_norm_conserved(g):
    """||u||_{L^2}^2 on [0,1]^2 should be conserved by Strang-split GP.

    For the IC u_0 = sin(pi x) sin(pi y), ||u_0||_2^2 = 1/4 exactly.
    The split integrator preserves this to 2nd-order in dt plus
    spectral-accuracy in space.
    """
    t_eval = 0.3
    grid_n = 64
    n_steps = 2000

    xs, ys, u = gp_reference_solve(
        g=g, t_eval=t_eval, grid_n=grid_n, n_steps=n_steps
    )

    # Integral ≈ mean * (1 - 0) * (1 - 0) for a uniform grid on [0, 1]^2
    mag2 = u.real**2 + u.imag**2
    norm_sq = float(np.mean(mag2))

    # Exact value: <sin^2>_x <sin^2>_y = 1/2 * 1/2 = 1/4
    target = 0.25

    # Strang split preserves norm to ~1% for g = 1, dt = 1.5e-4, 2nd-order.
    # At g = 2 we allow slightly more slack; nonlinearity amplifies roundoff.
    rel_err = abs(norm_sq - target) / target
    assert rel_err < 0.05, f"g={g}: norm drifted {rel_err*100:.2f}% (mean|u|^2 = {norm_sq:.4f}, expected 0.25)"


def test_gp_ref_at_t_zero_returns_IC():
    """With n_steps=0, solver should return the initial condition exactly."""
    xs, ys, u = gp_reference_solve(g=1.0, t_eval=0.0, grid_n=32, n_steps=0)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    assert float(np.max(np.abs(u.real - u0))) < 1e-12
    assert float(np.max(np.abs(u.imag))) < 1e-12
