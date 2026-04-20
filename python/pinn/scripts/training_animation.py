"""Animated demo: hard-constraint PINN converging on the 2D heat equation.

Produces a GIF showing three panels, updated every N iterations:

    |  u_pred   |  u_true   |  |u_pred - u_true|  |

The demo intentionally uses a small SIREN (H = 16, 1000 iter total) so
the animation is short (~15 frames) and the convergence is visible. The
GIF is suitable for embedding on GitHub, portfolio pages, or Twitter.

Output: docs/images/pinn_training_demo.gif
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax
from jax import random
from matplotlib.animation import FuncAnimation, PillowWriter

from pinn.networks import init_siren
from pinn.pdes import heat

T_EVAL = heat.T_MAX * 0.7  # time slice to visualize
GRID_N = 48
HIDDEN = 20
TOTAL_ITERS = 2000
FRAMES = 20
SEED = 7


def main():
    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
    rng = random.PRNGKey(SEED)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=HIDDEN, in_dim=3, out_dim=1)

    optimizer = optax.adam(1e-3)
    opt_state = optimizer.init(params)

    def loss_fn(params, xyt_colloc):
        return heat.heat_hard_residual_loss(model, params, xyt_colloc)

    @jax.jit
    def step(params, opt_state, xyt):
        loss, grads = jax.value_and_grad(loss_fn)(params, xyt)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    def sample(rng, n):
        k1, k2, k3 = random.split(rng, 3)
        x = random.uniform(k1, (n,))
        y = random.uniform(k2, (n,))
        t = random.uniform(k3, (n,)) * heat.T_MAX
        return jnp.stack([x, y, t], axis=-1)

    # Eval grid
    xs = jnp.linspace(0.5 / GRID_N, 1 - 0.5 / GRID_N, GRID_N)
    ys = jnp.linspace(0.5 / GRID_N, 1 - 0.5 / GRID_N, GRID_N)
    xx, yy = jnp.meshgrid(xs, ys)
    tt = jnp.full_like(xx, T_EVAL)
    pts = jnp.stack([xx.flatten(), yy.flatten(), tt.flatten()], axis=-1)
    u_true = np.array(heat.heat_true(pts[:, 0], pts[:, 1], pts[:, 2]).reshape(xx.shape))

    @jax.jit
    def predict(params):
        return jax.vmap(lambda v: heat.heat_u_hard(model, params, v))(pts).reshape(xx.shape)

    # Pre-train and collect frames
    print(f"Training {TOTAL_ITERS} iters, capturing {FRAMES} frames...")
    iters_per_frame = max(1, TOTAL_ITERS // FRAMES)
    frames = []
    rng_state = rng
    for frame_idx in range(FRAMES):
        # Train for a chunk
        for _ in range(iters_per_frame):
            rng_state, k = random.split(rng_state)
            batch = sample(k, 1024)
            params, opt_state, _ = step(params, opt_state, batch)
        u_pred = np.array(predict(params))
        rms = float(np.sqrt(np.mean((u_pred - u_true) ** 2)))
        frames.append({
            "iter": (frame_idx + 1) * iters_per_frame,
            "u_pred": u_pred,
            "u_true": u_true,
            "rms": rms,
        })
        print(f"  frame {frame_idx+1}/{FRAMES}  iter={frames[-1]['iter']}  RMS={rms:.2e}")

    # Render animation
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    vmin, vmax = float(u_true.min()), float(u_true.max())

    im0 = axes[0].imshow(frames[0]["u_pred"], cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower",
                         extent=[0, 1, 0, 1])
    axes[0].set_title("PINN prediction", fontsize=11)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    im1 = axes[1].imshow(u_true, cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower",
                         extent=[0, 1, 0, 1])
    axes[1].set_title("Analytic truth", fontsize=11)
    axes[1].set_xticks([]); axes[1].set_yticks([])

    err_vmax = max(np.abs(f["u_pred"] - f["u_true"]).max() for f in frames)
    im2 = axes[2].imshow(np.abs(frames[0]["u_pred"] - frames[0]["u_true"]),
                         cmap="viridis", vmin=0, vmax=err_vmax, origin="lower",
                         extent=[0, 1, 0, 1])
    axes[2].set_title("|error|", fontsize=11)
    axes[2].set_xticks([]); axes[2].set_yticks([])

    fig.colorbar(im1, ax=axes[1], fraction=0.04)
    fig.colorbar(im2, ax=axes[2], fraction=0.04)

    title = fig.suptitle("", fontsize=12)

    def update(i):
        f = frames[i]
        im0.set_data(f["u_pred"])
        im2.set_data(np.abs(f["u_pred"] - f["u_true"]))
        title.set_text(
            f"Heat-PINN hard-constraint: iter {f['iter']} / {TOTAL_ITERS}    "
            f"RMS = {f['rms']:.2e}    (H = {HIDDEN}, t = {T_EVAL:.2f})"
        )
        return im0, im2, title

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False, interval=200)
    out = Path(__file__).resolve().parents[3] / "docs" / "images" / "pinn_training_demo.gif"
    print(f"Writing {out}...")
    anim.save(str(out), writer=PillowWriter(fps=6))
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
