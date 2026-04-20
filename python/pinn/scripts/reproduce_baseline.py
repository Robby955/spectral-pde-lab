"""Reproduce the 4-PDE matrix: soft-IC vs hard-constraint ansatz in JAX/CPU.

Runs each of ``(heat, advection, poisson, schrodinger) x (soft, hard)``
across 3 seeds at H = 20, 2000 iter, n_colloc = 1024. This is the JAX
counterpart of the TS ``scripts/pinn-convergence-study.ts`` baseline.

Expected pattern (mean RMS over 3 seeds on CPU, approximate):

    heat         soft ~2e-2    hard ~1e-4     400x gap (hard dominates)
    poisson      soft ~6e-2    hard ~3e-5   2000x gap (hard dominates)
    advection    soft ~2e-2    hard ~3e-2   hard loses (ansatz bias)
    schrodinger  soft ~3e-1    hard ~3e-1   both fail (oscillation)

The advection and Schrodinger results are not bugs: the vanilla heat-
style ansatz ``u = u_0 + t * phi * f_theta`` is biased for diffusive
decay. Hyperbolic transport and dispersive oscillation need different
ansatz forms — see docs/PINN_ALL_PDES.md. The bare-minimum check here
is that IC and BC still hold *exactly* (verified in test_constraints.py)
regardless of whether training converges.

Takes about 1.5 minutes on an M-series Mac CPU.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax
import numpy as np

from pinn.train import train

SEEDS = (0, 1, 2)
HIDDEN = 20
ITERS = 2000
N_COLLOC = 1024
M_IC_OR_BC = 256

PDES = ("heat", "advection", "poisson", "schrodinger")
# Per-PDE method list: the "structure-matched" ansatz is added for PDE
# classes where the vanilla heat-style ansatz fails.
PDE_METHODS = {
    "heat": ("soft", "hard"),
    "advection": ("soft", "hard", "char"),       # char: method-of-characteristics
    "poisson": ("soft", "hard"),
    "schrodinger": ("soft", "hard", "phase"),    # phase: eigenmode phase-rotation
}


def _kwargs_for(pde: str, method: str, seed: int) -> dict:
    common = dict(seed=seed, hidden=HIDDEN, n_colloc=N_COLLOC, iters=ITERS, log_every=500)
    if method == "soft":
        if pde == "poisson":
            common["m_bc"] = M_IC_OR_BC
        else:
            common["m_ic"] = M_IC_OR_BC
    return common


def main():
    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
    print(f"JAX devices: {jax.devices()}")

    records = []
    for pde in PDES:
        for method in PDE_METHODS[pde]:
            for seed in SEEDS:
                t0 = time.time()
                result = train(pde, method, **_kwargs_for(pde, method, seed))
                wall = time.time() - t0
                records.append(
                    {
                        "pde": pde,
                        "method": method,
                        "seed": seed,
                        "final_rms": result["final_rms"],
                        "wall_sec": wall,
                    }
                )
                print(
                    f"  [{pde:<12s} {method:<5s} seed={seed}] "
                    f"RMS = {result['final_rms']:.4e}   "
                    f"({wall:.1f}s)"
                )

    print()
    print("=" * 76)
    print(f"{'PDE':<14s} {'method':<7s} {'mean RMS':>12s} {'std':>12s} {'mean wall':>12s}")
    print("-" * 76)

    summary = {}
    for pde in PDES:
        summary[pde] = {}
        for method in PDE_METHODS[pde]:
            rmss = [r["final_rms"] for r in records if r["pde"] == pde and r["method"] == method]
            walls = [r["wall_sec"] for r in records if r["pde"] == pde and r["method"] == method]
            summary[pde][method] = {
                "mean_rms": float(np.mean(rmss)),
                "std_rms": float(np.std(rmss)),
                "mean_wall_sec": float(np.mean(walls)),
            }
            print(
                f"{pde:<14s} {method:<7s} "
                f"{summary[pde][method]['mean_rms']:>12.4e} "
                f"{summary[pde][method]['std_rms']:>12.4e} "
                f"{summary[pde][method]['mean_wall_sec']:>10.1f}s"
            )
    print("=" * 76)

    # Best-method gain over soft baseline
    print()
    print(f"{'PDE':<14s} {'soft RMS':>12s} {'best method':>12s} {'best RMS':>12s} {'gain':>12s}")
    print("-" * 68)
    for pde in PDES:
        s = summary[pde]["soft"]["mean_rms"]
        best_method, best_rms = min(
            ((m, summary[pde][m]["mean_rms"]) for m in PDE_METHODS[pde] if m != "soft"),
            key=lambda x: x[1],
        )
        gain = s / best_rms
        print(f"{pde:<14s} {s:>12.4e} {best_method:>12s} {best_rms:>12.4e} {gain:>11.1f}×")

    # Save
    out_dir = Path("results/reproduce")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "reproduce_all_pdes.json"
    with out_path.open("w") as f:
        json.dump(
            {
                "config": {
                    "seeds": list(SEEDS),
                    "hidden": HIDDEN,
                    "iters": ITERS,
                    "n_colloc": N_COLLOC,
                    "m_ic_or_bc": M_IC_OR_BC,
                },
                "records": records,
                "summary": summary,
            },
            f,
            indent=2,
        )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
