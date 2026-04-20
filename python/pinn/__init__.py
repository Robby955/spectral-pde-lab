"""PINN JAX/Flax implementation for GPU-scale experiments.

Public API is re-exported here so callers can do::

    from pinn import Siren, init_siren, heat_hard_constraint_loss, train_heat_hard

See python/scripts/ for runnable experiments.
"""

from pinn.networks import Siren, init_siren, siren_apply
from pinn.problems import (
    T_MAX,
    ALPHA_HEAT,
    heat_true,
    heat_hard_constraint,
    heat_hard_constraint_residual_loss,
    heat_soft_loss,
    rms_against_truth,
)
from pinn.train import train_heat_soft, train_heat_hard

__all__ = [
    "Siren",
    "init_siren",
    "siren_apply",
    "T_MAX",
    "ALPHA_HEAT",
    "heat_true",
    "heat_hard_constraint",
    "heat_hard_constraint_residual_loss",
    "heat_soft_loss",
    "rms_against_truth",
    "train_heat_soft",
    "train_heat_hard",
]
