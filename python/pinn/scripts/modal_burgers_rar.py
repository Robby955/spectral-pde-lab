"""Modal GPU: RAR vs uniform sampling on Burgers with the hard-constraint ansatz.

Tests the claim from Wu et al. 2023 that residual-adaptive sampling
rescues PINN training on shock-forming problems. Four sampling
strategies × 3 hidden widths × 3 seeds × 3000 iter = 36 runs,
~$0.15-0.25 Modal L4.

Strategies:
    - uniform (baseline, same as modal_three_experiments.py)
    - RAR gamma=1 (standard Wu et al. weighting)
    - RAR gamma=2 (more aggressive concentration on high-residual)
    - RAR gamma=0.5 (gentler, closer to uniform)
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
    )
    .add_local_python_source("pinn", copy=True)
)

app = modal.App("pinn-burgers-rar", image=image)
results_vol = modal.Volume.from_name("pinn-results", create_if_missing=True)


@app.function(
    gpu="L4",
    timeout=60 * 60,
    volumes={"/results": results_vol},
)
def run_burgers_rar(
    h_values: list[int],
    gammas: list[float],
    seeds: int,
    iters: int,
) -> dict:
    import json
    import os
    import time
    import numpy as np
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    import jax
    from pinn.train import train_burgers_hard
    from pinn.train_rar import train_burgers_hard_rar

    print(f"=== Burgers RAR sweep === {jax.devices()}")
    records = []
    methods = [("uniform", None)] + [(f"rar_g{g}", g) for g in gammas]
    total = len(methods) * len(h_values) * seeds
    done = 0

    for method_name, gamma in methods:
        for H in h_values:
            rms_vals = []
            wall_vals = []
            for seed in range(seeds):
                t0 = time.time()
                if gamma is None:
                    result = train_burgers_hard(
                        seed=seed, hidden=H, n_colloc=2048,
                        iters=iters, log_every=iters + 1,
                    )
                else:
                    result = train_burgers_hard_rar(
                        seed=seed, hidden=H,
                        n_pool=10_000, n_colloc=2048, n_uniform=512,
                        rebalance_every=100, gamma=gamma,
                        iters=iters, log_every=iters + 1,
                    )
                wall = time.time() - t0
                rms_vals.append(result["final_rms"])
                wall_vals.append(wall)
                done += 1
                print(f"  [{done:3d}/{total}] {method_name:<10s} H={H:<4d} seed={seed}  "
                      f"RMS={result['final_rms']:.4e}  wall={wall:.1f}s")

            records.append({
                "method": method_name, "gamma": gamma, "hidden": H,
                "seeds": seeds, "iters": iters,
                "rms_values": rms_vals, "wall_values": wall_vals,
                "mean_rms": float(np.mean(rms_vals)),
                "std_rms": float(np.std(rms_vals)),
                "mean_wall_sec": float(np.mean(wall_vals)),
            })

    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {
        "experiment": "burgers_rar",
        "records": records,
        "config": {
            "h_values": h_values, "gammas": gammas,
            "seeds": seeds, "iters": iters,
        },
    }
    path = f"/results/burgers_rar_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    results_vol.commit()
    print(f"Wrote {path}")
    return payload


@app.local_entrypoint()
def main(
    h_values: str = "32,64,128",
    gammas: str = "0.5,1.0,2.0",
    seeds: int = 3,
    iters: int = 3000,
):
    h_list = [int(x) for x in h_values.split(",") if x.strip()]
    g_list = [float(x) for x in gammas.split(",") if x.strip()]

    print(f"Burgers RAR sweep: H={h_list}, gammas={g_list}, seeds={seeds}")
    print(f"Total runs: {(1 + len(g_list)) * len(h_list) * seeds}")

    handle = run_burgers_rar.spawn(h_list, g_list, seeds, iters)
    print(f"Spawned: {handle.object_id}")
    print("Pull from Modal volume when done:")
    print("  modal volume get pinn-results /burgers_rar_*.json python/results/scaling/")
