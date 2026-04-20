"""Modal GPU: scaling sweep across all 4 PDEs with their best ansatz.

Runs the H × N grid for each PDE using the ansatz that worked in the
single-PDE study. Produces four JSON files (one per PDE) on the Modal
volume, plus a combined summary written locally.

Expected cost: ~$2-3, ~1-2 hours on L4.

Invocation:
    modal run pinn/scripts/modal_four_pde_scaling.py

To restrict (e.g. just advection):
    modal run pinn/scripts/modal_four_pde_scaling.py::main --pdes advection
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
        "matplotlib>=3.8",
    )
    .add_local_python_source("pinn", copy=True)
)

app = modal.App("pinn-four-pde-scaling", image=image)
results_vol = modal.Volume.from_name("pinn-results", create_if_missing=True)


# Per-PDE (pde_key, method) — method is the ansatz we showed wins:
PDE_METHODS = {
    "heat": "hard",         # Lu-Pestourie ansatz
    "advection": "char",    # characteristic-coord ansatz (10^9 gain)
    "poisson": "hard",      # phi * f ansatz
    "schrodinger": "phase", # phase-rotated ansatz (63,000x gain)
}


@app.function(
    gpu="L4",
    timeout=60 * 60 * 2,  # 2h ceiling per PDE
    volumes={"/results": results_vol},
)
def run_pde_sweep(
    pde_key: str,
    method: str,
    h_values: list[int],
    colloc_values: list[int],
    seeds: int,
    iters: int,
    lr: float,
) -> dict:
    import json
    import os
    import time
    import numpy as np

    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    import jax
    from pinn.train import train

    print(f"=== {pde_key} ({method}) === JAX devices: {jax.devices()}")

    records = []
    total = len(h_values) * len(colloc_values) * seeds
    done = 0

    for H in h_values:
        for N in colloc_values:
            rms_vals = []
            wall_vals = []
            for seed in range(seeds):
                t0 = time.time()
                result = train(
                    pde_key, method,
                    seed=seed, hidden=H, n_colloc=N,
                    lr=lr, iters=iters, log_every=max(1, iters // 3),
                )
                wall = time.time() - t0
                rms_vals.append(result["final_rms"])
                wall_vals.append(wall)
                done += 1
                print(
                    f"  [{done:3d}/{total}] {pde_key:<11s} H={H:<4d} N={N:<6d} "
                    f"seed={seed}  RMS={result['final_rms']:.4e}  "
                    f"wall={wall:.1f}s"
                )

            records.append({
                "pde": pde_key,
                "method": method,
                "hidden": H,
                "n_colloc": N,
                "seeds": seeds,
                "iters": iters,
                "rms_values": rms_vals,
                "wall_values": wall_vals,
                "mean_rms": float(np.mean(rms_vals)),
                "std_rms": float(np.std(rms_vals)),
                "median_rms": float(np.median(rms_vals)),
                "mean_wall_sec": float(np.mean(wall_vals)),
            })

    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {
        "pde": pde_key,
        "method": method,
        "platform": "modal_L4_gpu",
        "config": {
            "h_values": h_values, "colloc_values": colloc_values,
            "seeds": seeds, "iters": iters, "lr": lr,
        },
        "records": records,
    }
    path = f"/results/four_pde_{pde_key}_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    results_vol.commit()
    print(f"Wrote {path}")
    return payload


@app.local_entrypoint()
def main(
    pdes: str = "heat,advection,poisson,schrodinger",
    h_values: str = "16,32,64,128",
    colloc: str = "1000,10000,100000",
    seeds: int = 3,
    iters: int = 2000,
    lr: float = 1e-3,
):
    import json
    import time
    from pathlib import Path

    pde_list = [p.strip() for p in pdes.split(",") if p.strip()]
    h_list = [int(x) for x in h_values.split(",") if x.strip()]
    n_list = [int(x) for x in colloc.split(",") if x.strip()]

    print(f"Sweep: PDEs={pde_list}")
    print(f"       H={h_list}  N={n_list}  seeds={seeds}  iters={iters}")
    print()

    # Kick off one Modal function per PDE in PARALLEL using spawn()
    # so the L4 containers run concurrently.
    handles = []
    for pde in pde_list:
        method = PDE_METHODS[pde]
        handles.append(
            (pde, method, run_pde_sweep.spawn(pde, method, h_list, n_list, seeds, iters, lr))
        )

    print(f"Launched {len(handles)} parallel sweeps. Waiting for completion...")
    all_results = {}
    for pde, method, handle in handles:
        payload = handle.get()
        all_results[pde] = payload
        print(f"  ✓ {pde} ({method}) done: {len(payload['records'])} records")

    # Save combined locally
    local_dir = Path("results/scaling")
    local_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    local_path = local_dir / f"four_pde_all_{stamp}.json"
    with local_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved combined: {local_path}")

    # Brief summary
    print()
    print("Best config per PDE (lowest mean RMS):")
    for pde, data in all_results.items():
        best = min(data["records"], key=lambda r: r["mean_rms"])
        print(
            f"  {pde:<12s} ({data['method']})  "
            f"H={best['hidden']:<4d} N={best['n_colloc']:<6d}  "
            f"RMS={best['mean_rms']:.4e} ± {best['std_rms']:.2e}  "
            f"({best['mean_wall_sec']:.1f}s/seed)"
        )
