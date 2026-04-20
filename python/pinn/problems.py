"""Backward-compat shim: re-exports heat-PDE surface from ``pinn.pdes.heat``.

New PDE modules live in ``pinn.pdes.{heat,advection,poisson,schrodinger}``.
The old flat ``pinn.problems`` import path is preserved here so existing
tests and scripts that import from ``pinn.problems`` keep working.
"""

from __future__ import annotations

from pinn.pdes.heat import (
    ALPHA_HEAT,
    PI,
    T_MAX,
    heat_hard_residual_loss as heat_hard_constraint_residual_loss,
    heat_residual_hard,
    heat_residual_soft,
    heat_rms,
    heat_soft_loss,
    heat_true,
    heat_u_hard as heat_hard_constraint,
    heat_u_soft,
)


def u0(x, y):
    """Backward-compat: heat IC."""
    import jax.numpy as jnp
    return jnp.sin(PI * x) * jnp.sin(PI * y)


def rms_against_truth(u_fn, t, grid_n=32):
    """Backward-compat shim. Prefer ``heat_rms`` / ``adv_rms`` / ``poisson_rms`` /
    ``schr_rms_complex`` from the per-PDE modules.
    """
    return heat_rms(u_fn, t=t, grid_n=grid_n)


__all__ = [
    "ALPHA_HEAT",
    "T_MAX",
    "heat_true",
    "heat_u_soft",
    "heat_residual_soft",
    "heat_soft_loss",
    "heat_hard_constraint",
    "heat_residual_hard",
    "heat_hard_constraint_residual_loss",
    "u0",
    "rms_against_truth",
]
