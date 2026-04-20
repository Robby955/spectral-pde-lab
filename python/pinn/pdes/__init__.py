"""Per-PDE ansatz + residual + truth modules.

Each module exports the same surface:

- ``<pde>_true(xyt)``  analytic reference solution
- ``<pde>_u_soft(model, params, xyt)``  raw-network output as u
- ``<pde>_u_hard(model, params, xyt)``  hard-constraint ansatz output
- ``<pde>_residual_soft / _hard(model, params, xyt)``  PDE residual
- ``<pde>_soft_loss(model, params, colloc, ic_or_bc, ...)``  total soft loss
- ``<pde>_hard_residual_loss(model, params, colloc)``  residual-only

The ``_hard`` variants have IC (and BC where applicable) exact by construction,
so they need no penalty for those terms. See ``pinn/pdes/<name>.py`` for the
specific ansatz derivation and the boundary-condition type.
"""

from pinn.pdes import advection, heat, poisson, schrodinger

__all__ = ["advection", "heat", "poisson", "schrodinger"]
