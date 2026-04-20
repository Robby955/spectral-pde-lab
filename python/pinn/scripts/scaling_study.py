"""Hard-constraint heat-PINN scaling study.

Sweeps hidden width ``H`` and collocation count ``N`` with multiple seeds
per point. Logs final RMS + wall-clock to JSON and emits a log-log scaling
plot. Designed to run on a single A100 in ~8 min for a full sweep, or on
CPU in ~40 min for a reduced sweep.

Usage (defaults sized for a laptop-CPU dry run):

    python -m pinn.scripts.scaling_study

Full GPU sweep:

    python -m pinn.scripts.scaling_study \\
        --H 16,32,64,128,256 \\
        --colloc 1000,10000,100000 \\
        --seeds 3

The output JSON is the research artifact; the PNG is for the README.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np

from pinn.train import train_heat_hard


@dataclass
class RunConfig:
    hidden_widths: tuple[int, ...]
    n_colloc_values: tuple[int, ...]
    seeds: int
    iters: int
    lr: float


def _parse_int_list(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x.strip())


def _count_params(hidden: int, in_dim: int = 3, out_dim: int = 1) -> int:
    """3-layer SIREN with biases: (in*H + H) + (H*H + H) + (H*out + out)."""
    return (
        in_dim * hidden + hidden
        + hidden * hidden + hidden
        + hidden * out_dim + out_dim
    )


def run_sweep(cfg: RunConfig):
    """Execute the sweep. Returns list of records."""
    records = []
    total = len(cfg.hidden_widths) * len(cfg.n_colloc_values) * cfg.seeds
    done = 0

    for H in cfg.hidden_widths:
        for N in cfg.n_colloc_values:
            rms_vals = []
            wall_vals = []
            for seed in range(cfg.seeds):
                t0 = time.time()
                result = train_heat_hard(
                    seed=seed,
                    hidden=H,
                    n_colloc=N,
                    lr=cfg.lr,
                    iters=cfg.iters,
                    log_every=max(1, cfg.iters // 5),
                )
                wall = time.time() - t0
                rms_vals.append(result["final_rms"])
                wall_vals.append(wall)
                done += 1
                print(
                    f"  [{done:3d}/{total}] H={H:<4d} N={N:<6d} seed={seed}  "
                    f"RMS={result['final_rms']:.4e}  "
                    f"wall={wall:.1f}s"
                )

            records.append(
                {
                    "hidden": H,
                    "n_colloc": N,
                    "n_params": _count_params(H),
                    "seeds": cfg.seeds,
                    "iters": cfg.iters,
                    "rms_values": rms_vals,
                    "wall_values": wall_vals,
                    "mean_rms": float(np.mean(rms_vals)),
                    "std_rms": float(np.std(rms_vals)),
                    "median_rms": float(np.median(rms_vals)),
                    "mean_wall_sec": float(np.mean(wall_vals)),
                }
            )
    return records


def plot_scaling(records: list[dict], out_path: Path):
    """Log-log plot: mean RMS vs parameter count, one line per N."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot")
        return

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    n_values = sorted({r["n_colloc"] for r in records})
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(1, len(n_values) - 1)) for i in range(len(n_values))]

    for color, N in zip(colors, n_values):
        group = [r for r in records if r["n_colloc"] == N]
        group.sort(key=lambda r: r["n_params"])
        xs = [r["n_params"] for r in group]
        ys = [r["mean_rms"] for r in group]
        stds = [r["std_rms"] for r in group]
        lows = [max(1e-8, y - s) for y, s in zip(ys, stds)]
        highs = [y + s for y, s in zip(ys, stds)]

        ax.plot(xs, ys, "o-", color=color, label=f"N = {N:,}", linewidth=1.7)
        ax.fill_between(xs, lows, highs, color=color, alpha=0.15)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("parameter count")
    ax.set_ylabel("final RMS (analytic baseline)")
    ax.set_title("Heat-PINN hard-constraint scaling")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", default="16,32,64,128", type=str)
    p.add_argument("--colloc", default="1000,10000", type=str)
    p.add_argument("--seeds", default=3, type=int)
    p.add_argument("--iters", default=2000, type=int)
    p.add_argument("--lr", default=1e-3, type=float)
    p.add_argument("--out-dir", default="results/scaling", type=str)
    args = p.parse_args()

    cfg = RunConfig(
        hidden_widths=_parse_int_list(args.H),
        n_colloc_values=_parse_int_list(args.colloc),
        seeds=args.seeds,
        iters=args.iters,
        lr=args.lr,
    )

    os.environ.setdefault("JAX_PLATFORM_NAME", os.environ.get("JAX_PLATFORM_NAME", "cpu"))
    print(f"JAX devices: {jax.devices()}")
    print(
        f"Sweep: H={list(cfg.hidden_widths)}  "
        f"N={list(cfg.n_colloc_values)}  "
        f"seeds={cfg.seeds}  iters={cfg.iters}"
    )

    t0 = time.time()
    records = run_sweep(cfg)
    total_wall = time.time() - t0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"run_{stamp}.json"
    with json_path.open("w") as f:
        json.dump(
            {
                "config": vars(args),
                "total_wall_sec": total_wall,
                "records": records,
            },
            f,
            indent=2,
        )
    print(f"Wrote {json_path}")

    plot_scaling(records, out_dir / f"run_{stamp}.png")

    print()
    print("Best configurations (lowest mean RMS):")
    best = sorted(records, key=lambda r: r["mean_rms"])[:5]
    for r in best:
        print(
            f"  H={r['hidden']:<4d} N={r['n_colloc']:<6d}  "
            f"params={r['n_params']:<6d}  "
            f"RMS={r['mean_rms']:.4e} ± {r['std_rms']:.2e}  "
            f"({r['mean_wall_sec']:.1f}s/seed)"
        )


if __name__ == "__main__":
    main()
