"""Modal-deployable GPU scaling sweep for the hard-constraint heat-PINN.

Usage (after `pip install modal` and `modal setup`):

    modal run pinn/scripts/modal_scaling.py

or with overrides:

    modal run pinn/scripts/modal_scaling.py::main --h-values 16,32,64,128,256 --colloc 1000,10000,100000

Cost estimate: ~$0.15 on an L4, ~$0.17 on an A100-40GB spot, full sweep
(45 configs x 3 seeds). Pick `gpu="L4"` below unless you need more VRAM.

On first invocation Modal builds the image (~2 min). Subsequent runs
cached. Each training run is short (10-30s) so preemption is harmless.

Results are written to Modal's persistent volume and also downloaded
locally to ``results/scaling/modal_run_<date>.json``.
"""

from __future__ import annotations

# `modal` is intentionally imported at module load. If the caller doesn't have
# modal installed, they just run the local ``scaling_study.py`` instead.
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

app = modal.App("pinn-scaling", image=image)

# Persistent volume for run JSONs + plots
results_vol = modal.Volume.from_name(
    "pinn-results", create_if_missing=True
)


@app.function(
    gpu="L4",
    timeout=60 * 60,  # 1h ceiling; the sweep finishes in ~15 min
    volumes={"/results": results_vol},
)
def run_scaling_sweep(
    h_values: list[int],
    colloc_values: list[int],
    seeds: int,
    iters: int,
    lr: float,
) -> dict:
    """Execute the sweep on the Modal GPU."""
    import json
    import os
    import time
    from dataclasses import asdict

    # Force GPU for real
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    import jax

    print(f"JAX devices: {jax.devices()}")

    from pinn.scripts.scaling_study import RunConfig, run_sweep

    cfg = RunConfig(
        hidden_widths=tuple(h_values),
        n_colloc_values=tuple(colloc_values),
        seeds=seeds,
        iters=iters,
        lr=lr,
    )

    t0 = time.time()
    records = run_sweep(cfg)
    total_wall = time.time() - t0

    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {
        "platform": "modal_L4_gpu",
        "config": asdict(cfg),
        "records": records,
        "total_wall_sec": total_wall,
        "jax_devices": [str(d) for d in jax.devices()],
    }
    path = f"/results/modal_run_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    results_vol.commit()
    print(f"Wrote {path}")
    print(f"Total wall: {total_wall:.1f}s")

    return payload


@app.local_entrypoint()
def main(
    h_values: str = "16,32,64,128,256",
    colloc: str = "1000,10000,100000",
    seeds: int = 3,
    iters: int = 2000,
    lr: float = 1e-3,
):
    """Invoke the remote sweep and save a local copy of results."""
    import json
    import time
    from pathlib import Path

    h_list = [int(x) for x in h_values.split(",") if x.strip()]
    n_list = [int(x) for x in colloc.split(",") if x.strip()]

    print(f"Launching on Modal L4: H={h_list} N={n_list} seeds={seeds} iters={iters}")
    payload = run_scaling_sweep.remote(h_list, n_list, seeds, iters, lr)

    # Save local copy
    local_dir = Path("results/scaling")
    local_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    local_path = local_dir / f"modal_run_{stamp}.json"
    with local_path.open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved local copy: {local_path}")

    print()
    print("Best configurations (lowest mean RMS):")
    best = sorted(payload["records"], key=lambda r: r["mean_rms"])[:5]
    for r in best:
        print(
            f"  H={r['hidden']:<4d} N={r['n_colloc']:<6d}  "
            f"params={r['n_params']:<6d}  "
            f"RMS={r['mean_rms']:.4e} ± {r['std_rms']:.2e}  "
            f"({r['mean_wall_sec']:.1f}s/seed)"
        )
