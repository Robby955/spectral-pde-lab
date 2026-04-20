"""Modal GPU: GP phase-ansatz scaling with nonlinearity strength g.

The single-g=1.0 result (RMS 4.4e-3 vs spectral ref) shows the phase
ansatz handles nonlinear Schrödinger well. But how does the gain scale
with g? For weak nonlinearity (g → 0) we expect near-linear behavior
and very small RMS; for strong nonlinearity the network's correction
term can't catch all of the drift.

Sweep: g ∈ {0.1, 0.5, 1.0, 2.0, 4.0} × H ∈ {32, 64} × 3 seeds × 2000 iter.
30 runs total, ~$0.30 Modal L4, ~15 min wall.

Evaluation: spectral Strang-split reference (python/pinn/pdes/gp_reference.py)
with grid_n = 128, n_steps = 2000, then bilinear interp to PINN eval grid.
Verified to machine precision at g=0.
"""

from __future__ import annotations

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "jax[cuda12]==0.4.30",
        "flax==0.8.4",
        "optax==0.2.2",
        "numpy>=1.26",
        "scipy>=1.11",
        "matplotlib>=3.8",
    )
    .add_local_python_source("pinn", copy=True)
)

app = modal.App("pinn-gp-g-sweep", image=image)
results_vol = modal.Volume.from_name("pinn-results", create_if_missing=True)


@app.function(
    gpu="L4",
    timeout=60 * 60,
    volumes={"/results": results_vol},
)
def run_g_sweep(
    g_values: list[float],
    h_values: list[int],
    seeds: int,
    n_colloc: int,
    iters: int,
):
    import json
    import os
    import time
    import numpy as np
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    import jax
    from jax import random
    import jax.numpy as jnp
    import optax
    from pinn.networks import init_siren
    from pinn.pdes import gross_pitaevskii as gp
    from pinn.pdes.gp_reference import gp_rms_vs_spectral

    print(f"=== GP g-sweep === {jax.devices()}")

    # Patch the coupling per run by monkey-patching the module-level constant
    # (JAX doesn't support closure-bound constants well across traced funcs)
    original_g = gp.G_COUPLING

    records = []
    total = len(g_values) * len(h_values) * seeds
    done = 0

    for g in g_values:
        gp.G_COUPLING = g
        # Rebuild eval fn for this g (it pre-solves the reference)
        spec_rms_fn = gp_rms_vs_spectral(
            gp.gp_u_phase, t=gp.T_MAX, g=g,
            grid_n=32, ref_grid_n=128, ref_n_steps=2000,
        )

        for H in h_values:
            rms_vals = []
            wall_vals = []

            for seed in range(seeds):
                t0 = time.time()
                rng = random.PRNGKey(seed)
                rng, init_rng = random.split(rng)
                model, params = init_siren(init_rng, hidden=H, in_dim=3, out_dim=2)

                def loss_fn(params, xyt):
                    return gp.gp_phase_residual_loss(model, params, xyt)

                opt = optax.adam(1e-3)
                opt_state = opt.init(params)

                @jax.jit
                def step(params, opt_state, xyt):
                    loss, grads = jax.value_and_grad(loss_fn)(params, xyt)
                    updates, opt_state = opt.update(grads, opt_state)
                    params = optax.apply_updates(params, updates)
                    return params, opt_state, loss

                for _ in range(iters):
                    rng, k1, k2, k3 = random.split(rng, 4)
                    x = random.uniform(k1, (n_colloc,))
                    y = random.uniform(k2, (n_colloc,))
                    t = random.uniform(k3, (n_colloc,)) * gp.T_MAX
                    xyt = jnp.stack([x, y, t], axis=-1)
                    params, opt_state, _ = step(params, opt_state, xyt)

                rms = float(spec_rms_fn(model, params))
                wall = time.time() - t0
                rms_vals.append(rms)
                wall_vals.append(wall)
                done += 1
                print(f"  [{done:3d}/{total}] g={g:<4.2f} H={H:<4d} seed={seed}  "
                      f"RMS(vs spectral)={rms:.4e}  wall={wall:.1f}s")

            records.append({
                "g": g, "hidden": H, "seeds": seeds, "iters": iters, "n_colloc": n_colloc,
                "rms_values": rms_vals, "wall_values": wall_vals,
                "mean_rms": float(np.mean(rms_vals)),
                "std_rms": float(np.std(rms_vals)),
                "mean_wall_sec": float(np.mean(wall_vals)),
            })

    # Restore
    gp.G_COUPLING = original_g

    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {
        "experiment": "gp_g_sweep",
        "records": records,
        "config": {
            "g_values": g_values, "h_values": h_values,
            "seeds": seeds, "n_colloc": n_colloc, "iters": iters,
        },
    }
    path = f"/results/gp_g_sweep_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    results_vol.commit()
    print(f"Wrote {path}")
    return payload


@app.local_entrypoint()
def main(
    g_values: str = "0.1,0.5,1.0,2.0,4.0",
    h_values: str = "32,64",
    seeds: int = 3,
    n_colloc: int = 1024,
    iters: int = 2000,
):
    g_list = [float(x) for x in g_values.split(",") if x.strip()]
    h_list = [int(x) for x in h_values.split(",") if x.strip()]
    print(f"GP g-sweep on Modal L4:")
    print(f"  g={g_list}, H={h_list}, seeds={seeds}")
    print(f"  Total runs: {len(g_list) * len(h_list) * seeds}")

    # spawn so detached mode keeps the function alive past parent exit
    handle = run_g_sweep.spawn(g_list, h_list, seeds, n_colloc, iters)
    print(f"Spawned: {handle.object_id}")
    print("Pull results from Modal volume once done:")
    print("  modal volume get pinn-results /gp_g_sweep_*.json python/results/scaling/")
