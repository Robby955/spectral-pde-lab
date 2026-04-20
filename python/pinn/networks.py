"""SIREN network (Sitzmann et al. 2020) implemented in Flax/JAX.

Matches the TypeScript implementation at
``src/lib/pinn/core.ts :: createHeatPinnNetWithH`` bit-for-bit on
initialization bounds, activation constants, and forward arithmetic.
That 1:1 match is what lets the reproduction script validate the port.

Design notes
------------
- Inputs are scaled to ``[-1, 1]`` before the first linear layer (the
  caller is responsible for passing already-scaled inputs; see
  ``problems.py``).
- First linear layer uses ``uniform(-1/d, +1/d)`` where ``d`` = in_dim.
- Subsequent linear layers use ``uniform(-sqrt(6/fan_in)/omega_0, +)``.
- Activation is ``sin(omega_0 (Wx + b))``; ``omega_0 = 30`` is the
  high-frequency init used by the paper.
- Flax kernel shape is ``(in_features, out_features)``; bias is
  ``(out_features,)``. The kernel init reads ``fan_in = shape[0]``;
  the bias init uses a closure that captures the layer's fan-in.
"""

from __future__ import annotations

import math
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import random

SIREN_OMEGA_0: float = 30.0


def siren_init_first_kernel(
    rng: jax.Array, shape: tuple[int, ...], dtype: Any = jnp.float32
):
    """Sitzmann 2020 kernel init for the first SIREN layer.

    Flax passes kernel shape ``(in_features, out_features)``. We use
    fan_in = shape[0] for the bound.
    """
    fan_in = shape[0]
    bound = 1.0 / fan_in
    return random.uniform(rng, shape, dtype, -bound, bound)


def siren_init_inner_kernel(
    rng: jax.Array, shape: tuple[int, ...], dtype: Any = jnp.float32
):
    """Sitzmann 2020 kernel init for non-first SIREN layers."""
    fan_in = shape[0]
    bound = math.sqrt(6.0 / fan_in) / SIREN_OMEGA_0
    return random.uniform(rng, shape, dtype, -bound, bound)


def _uniform_bias_init(bound: float):
    """Build a bias initializer that draws uniform(-bound, +bound)."""

    def _init(rng: jax.Array, shape: tuple[int, ...], dtype: Any = jnp.float32):
        return random.uniform(rng, shape, dtype, -bound, bound)

    return _init


def _zeros_init(rng: jax.Array, shape: tuple[int, ...], dtype: Any = jnp.float32):
    del rng
    return jnp.zeros(shape, dtype)


class Siren(nn.Module):
    """3-layer SIREN. Matches the TS HeatPinnNet architecture.

    Attributes
    ----------
    hidden
        Width of the two hidden layers. Called ``H`` in the TS code.
    in_dim
        Input dimension (3 for heat-PINN: x, y, t).
    out_dim
        Output dimension (1 for heat / advection / Poisson; 2 for
        Schrödinger real + imag).
    """

    hidden: int = 20
    in_dim: int = 3
    out_dim: int = 1

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        first_bound = 1.0 / self.in_dim
        inner_bound = math.sqrt(6.0 / self.hidden) / SIREN_OMEGA_0

        # First layer: SIREN-init, sinusoidal activation
        h = nn.Dense(
            self.hidden,
            kernel_init=siren_init_first_kernel,
            bias_init=_uniform_bias_init(first_bound),
        )(x)
        h = jnp.sin(SIREN_OMEGA_0 * h)
        # Second layer
        h = nn.Dense(
            self.hidden,
            kernel_init=siren_init_inner_kernel,
            bias_init=_uniform_bias_init(inner_bound),
        )(h)
        h = jnp.sin(SIREN_OMEGA_0 * h)
        # Output layer: SIREN-init kernel, zero bias (standard SIREN convention)
        h = nn.Dense(
            self.out_dim,
            kernel_init=siren_init_inner_kernel,
            bias_init=_zeros_init,
        )(h)
        return h


def init_siren(
    rng: jax.Array,
    hidden: int = 20,
    in_dim: int = 3,
    out_dim: int = 1,
) -> tuple[Siren, Any]:
    """Instantiate a Siren module and its init params."""
    model = Siren(hidden=hidden, in_dim=in_dim, out_dim=out_dim)
    params = model.init(rng, jnp.zeros((in_dim,)))
    return model, params


def siren_apply(model: Siren, params: Any, x: jax.Array) -> jax.Array:
    """Apply the network. Inputs are a single ``(in_dim,)`` vector.

    Use ``jax.vmap(siren_apply, in_axes=(None, None, 0))`` to batch.
    """
    return model.apply(params, x)


def count_params(params: Any) -> int:
    """Total scalar parameters in a Flax params pytree."""
    leaves, _ = jax.tree_util.tree_flatten(params)
    return int(sum(leaf.size for leaf in leaves))
