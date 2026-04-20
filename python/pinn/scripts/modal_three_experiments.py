"""Modal GPU: three follow-up PINN experiments in parallel.

Ordered by research novelty:

    1. Gross-Pitaevskii (nonlinear Schrödinger). Tests whether the phase
       ansatz survives the cubic nonlinearity. Compares soft / hard /
       phase trainers at H x N grid.

    2. Burgers equation. Hyperbolic with shock formation. Expected to be
       the weakest regime for our ansatz family — quantifies the limit.

    3. Loss-balanced heat-PINN. Reproduces Wang et al. 2022 adaptive
       loss weighting and checks whether it fixes the H=256 instability
       observed in the plain heat soft baseline.

Each experiment runs in its own L4 container, in parallel via .spawn().
Total expected cost ~$1-2, wall ~30-60 min.

Results land on the `pinn-results` Modal volume as separate JSONs:
    three_exp_gp_<ts>.json
    three_exp_burgers_<ts>.json
    three_exp_balanced_<ts>.json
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

app = modal.App("pinn-three-experiments", image=image)
results_vol = modal.Volume.from_name("pinn-results", create_if_missing=True)


@app.function(
    gpu="L4",
    timeout=60 * 60 * 2,
    volumes={"/results": results_vol},
)
def run_gp(h_values: list[int], colloc_values: list[int], seeds: int, iters: int):
    import json
    import os
    import time
    import numpy as np
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    import jax
    from pinn.train import train

    print(f"=== Gross-Pitaevskii === {jax.devices()}")
    records = []
    methods = ("soft", "hard", "phase")
    total = len(methods) * len(h_values) * len(colloc_values) * seeds
    done = 0

    for method in methods:
        for H in h_values:
            for N in colloc_values:
                rms_vals = []
                wall_vals = []
                for seed in range(seeds):
                    t0 = time.time()
                    kwargs = dict(seed=seed, hidden=H, n_colloc=N, iters=iters,
                                  lr=1e-3, log_every=iters + 1)
                    if method == "soft":
                        kwargs["m_ic"] = 256
                    result = train("gross_pitaevskii", method, **kwargs)
                    wall = time.time() - t0
                    rms_vals.append(result["final_rms"])
                    wall_vals.append(wall)
                    done += 1
                    print(f"  [{done:3d}/{total}] GP {method:<6s} H={H:<4d} N={N:<6d} "
                          f"seed={seed}  RMS={result['final_rms']:.4e}  wall={wall:.1f}s")

                records.append({
                    "method": method, "hidden": H, "n_colloc": N, "seeds": seeds,
                    "iters": iters, "rms_values": rms_vals, "wall_values": wall_vals,
                    "mean_rms": float(np.mean(rms_vals)),
                    "std_rms": float(np.std(rms_vals)),
                    "mean_wall_sec": float(np.mean(wall_vals)),
                })

    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {"experiment": "gross_pitaevskii", "records": records,
               "config": {"h_values": h_values, "colloc_values": colloc_values,
                          "seeds": seeds, "iters": iters}}
    path = f"/results/three_exp_gp_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    results_vol.commit()
    print(f"Wrote {path}")
    return payload


@app.function(
    gpu="L4",
    timeout=60 * 60 * 2,
    volumes={"/results": results_vol},
)
def run_burgers(h_values: list[int], colloc_values: list[int], seeds: int, iters: int):
    import json
    import os
    import time
    import numpy as np
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    import jax
    from pinn.train import train

    print(f"=== Burgers === {jax.devices()}")
    records = []
    methods = ("soft", "hard")
    total = len(methods) * len(h_values) * len(colloc_values) * seeds
    done = 0

    for method in methods:
        for H in h_values:
            for N in colloc_values:
                rms_vals = []
                wall_vals = []
                for seed in range(seeds):
                    t0 = time.time()
                    kwargs = dict(seed=seed, hidden=H, n_colloc=N, iters=iters,
                                  lr=1e-3, log_every=iters + 1)
                    result = train("burgers", method, **kwargs)
                    wall = time.time() - t0
                    rms_vals.append(result["final_rms"])
                    wall_vals.append(wall)
                    done += 1
                    print(f"  [{done:3d}/{total}] Burgers {method:<4s} H={H:<4d} N={N:<6d} "
                          f"seed={seed}  RMS={result['final_rms']:.4e}  wall={wall:.1f}s")

                records.append({
                    "method": method, "hidden": H, "n_colloc": N, "seeds": seeds,
                    "iters": iters, "rms_values": rms_vals, "wall_values": wall_vals,
                    "mean_rms": float(np.mean(rms_vals)),
                    "std_rms": float(np.std(rms_vals)),
                    "mean_wall_sec": float(np.mean(wall_vals)),
                })

    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {"experiment": "burgers", "records": records,
               "config": {"h_values": h_values, "colloc_values": colloc_values,
                          "seeds": seeds, "iters": iters}}
    path = f"/results/three_exp_burgers_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    results_vol.commit()
    print(f"Wrote {path}")
    return payload


@app.function(
    gpu="L4",
    timeout=60 * 60 * 2,
    volumes={"/results": results_vol},
)
def run_loss_balanced(h_values: list[int], colloc_values: list[int], seeds: int, iters: int):
    """Compare heat/soft (fixed lam=5) vs heat/soft_balanced (adaptive lam) at
    the H × N grid. Expected: balanced version recovers a cleaner scaling curve."""
    import json
    import os
    import time
    import numpy as np
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    import jax
    from pinn.train import train_heat_soft
    from pinn.train_loss_balanced import train_heat_soft_balanced

    print(f"=== Loss-balanced heat === {jax.devices()}")
    records = []
    total = 2 * len(h_values) * len(colloc_values) * seeds
    done = 0

    for method_name, trainer in (("soft_fixed", train_heat_soft),
                                 ("soft_balanced", train_heat_soft_balanced)):
        for H in h_values:
            for N in colloc_values:
                rms_vals = []
                wall_vals = []
                lam_vals = []
                for seed in range(seeds):
                    t0 = time.time()
                    common = dict(seed=seed, hidden=H, n_colloc=N, m_ic=256,
                                  iters=iters, lr=1e-3, log_every=iters + 1)
                    if method_name == "soft_balanced":
                        common["rebalance_every"] = 100
                    result = trainer(**common)
                    wall = time.time() - t0
                    rms_vals.append(result["final_rms"])
                    wall_vals.append(wall)
                    if method_name == "soft_balanced":
                        lam_vals.append(result["final_lam"])
                    done += 1
                    print(f"  [{done:3d}/{total}] {method_name:<14s} H={H:<4d} N={N:<6d} "
                          f"seed={seed}  RMS={result['final_rms']:.4e}  wall={wall:.1f}s")

                records.append({
                    "method": method_name, "hidden": H, "n_colloc": N, "seeds": seeds,
                    "iters": iters, "rms_values": rms_vals, "wall_values": wall_vals,
                    "final_lams": lam_vals,
                    "mean_rms": float(np.mean(rms_vals)),
                    "std_rms": float(np.std(rms_vals)),
                    "mean_wall_sec": float(np.mean(wall_vals)),
                })

    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {"experiment": "loss_balanced", "records": records,
               "config": {"h_values": h_values, "colloc_values": colloc_values,
                          "seeds": seeds, "iters": iters}}
    path = f"/results/three_exp_balanced_{stamp}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    results_vol.commit()
    print(f"Wrote {path}")
    return payload


@app.local_entrypoint()
def main(
    h_values: str = "16,32,64,128",
    colloc: str = "1000,10000",
    seeds: int = 3,
    iters: int = 2000,
):
    h_list = [int(x) for x in h_values.split(",") if x.strip()]
    n_list = [int(x) for x in colloc.split(",") if x.strip()]

    print(f"3-experiment sweep: H={h_list}  N={n_list}  seeds={seeds}  iters={iters}")
    gp_h = run_gp.spawn(h_list, n_list, seeds, iters)
    bu_h = run_burgers.spawn(h_list, n_list, seeds, iters)
    lb_h = run_loss_balanced.spawn(h_list, n_list, seeds, iters)

    print("3 parallel L4 containers launched.")
    print(f"  GP:            {gp_h.object_id}")
    print(f"  Burgers:       {bu_h.object_id}")
    print(f"  Loss-balanced: {lb_h.object_id}")

    gp_res = gp_h.get()
    bu_res = bu_h.get()
    lb_res = lb_h.get()

    print("\n=== GROSS-PITAEVSKII best-per-method ===")
    for method in ("soft", "hard", "phase"):
        recs = [r for r in gp_res["records"] if r["method"] == method]
        if recs:
            b = min(recs, key=lambda r: r["mean_rms"])
            print(f"  {method:<6s} H={b['hidden']:<3d} N={b['n_colloc']:<6d} "
                  f"RMS={b['mean_rms']:.4e} ± {b['std_rms']:.2e}")

    print("\n=== BURGERS best-per-method ===")
    for method in ("soft", "hard"):
        recs = [r for r in bu_res["records"] if r["method"] == method]
        if recs:
            b = min(recs, key=lambda r: r["mean_rms"])
            print(f"  {method:<6s} H={b['hidden']:<3d} N={b['n_colloc']:<6d} "
                  f"RMS={b['mean_rms']:.4e} ± {b['std_rms']:.2e}")

    print("\n=== LOSS-BALANCED heat-PINN best-per-method ===")
    for method in ("soft_fixed", "soft_balanced"):
        recs = [r for r in lb_res["records"] if r["method"] == method]
        if recs:
            b = min(recs, key=lambda r: r["mean_rms"])
            print(f"  {method:<14s} H={b['hidden']:<3d} N={b['n_colloc']:<6d} "
                  f"RMS={b['mean_rms']:.4e} ± {b['std_rms']:.2e}")
