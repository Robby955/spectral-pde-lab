"""Render the 4-PDE scaling plot from the Modal sweep JSON.

Produces two visualisations:

    docs/images/four_pde_scaling.png           one panel per PDE, log-log
    docs/images/four_pde_best_rms.png          single bar chart, best RMS per PDE

Usage:
    python -m pinn.scripts.plot_four_pde_scaling [path_to_json]

If no path is given, uses the most-recent ``results/scaling/four_pde_all_*.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PDE_COLORS = {
    "heat": "#60a5fa",
    "advection": "#f59e0b",
    "poisson": "#34d399",
    "schrodinger": "#a78bfa",
}

PDE_PRETTY = {
    "heat": "Heat (parabolic, hard-constraint ansatz)",
    "advection": "Advection (hyperbolic, char-coord ansatz)",
    "poisson": "Poisson (elliptic, φ·f ansatz)",
    "schrodinger": "Schrödinger (dispersive, phase-anchored ansatz)",
}

REPO = Path(__file__).resolve().parents[3]


def _find_latest():
    files = sorted(
        (REPO / "python" / "results" / "scaling").glob("four_pde_all_*.json"),
        key=lambda p: p.stat().st_mtime,
    )
    if not files:
        raise SystemExit(
            "No four_pde_all_*.json found. Run the Modal sweep first."
        )
    return files[-1]


def plot_per_pde(data, out_path: Path):
    pdes = list(data.keys())
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes_flat = axes.flatten()

    for ax, pde in zip(axes_flat, pdes):
        payload = data[pde]
        records = payload["records"]
        n_values = sorted({r["n_colloc"] for r in records})
        cmap = plt.get_cmap("viridis")
        colors = [cmap(i / max(1, len(n_values) - 1)) for i in range(len(n_values))]

        for color, N in zip(colors, n_values):
            group = sorted(
                [r for r in records if r["n_colloc"] == N],
                key=lambda r: r["hidden"],
            )
            xs = [r["hidden"] for r in group]
            ys = [r["mean_rms"] for r in group]
            stds = [r["std_rms"] for r in group]
            lows = [max(1e-12, y - s) for y, s in zip(ys, stds)]
            highs = [y + s for y, s in zip(ys, stds)]
            ax.plot(xs, ys, "o-", color=color, label=f"N = {N:,}", linewidth=1.8, markersize=7)
            ax.fill_between(xs, lows, highs, color=color, alpha=0.15)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("hidden width H")
        ax.set_ylabel("mean RMS (3 seeds)")
        ax.set_title(PDE_PRETTY[pde], fontsize=11, color=PDE_COLORS[pde])
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best", fontsize=8, framealpha=0.9)

    fig.suptitle(
        "4-PDE hard-constraint scaling on Modal L4 GPU (2000 iter, 3 seeds per point)",
        fontsize=13,
        y=1.00,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_best_rms(data, out_path: Path):
    """Single bar chart: best RMS per PDE, annotated with config."""
    pdes = list(data.keys())
    best_per = {}
    for pde in pdes:
        recs = data[pde]["records"]
        b = min(recs, key=lambda r: r["mean_rms"])
        best_per[pde] = b

    fig, ax = plt.subplots(figsize=(10, 5.5))
    xs = range(len(pdes))
    ys = [best_per[p]["mean_rms"] for p in pdes]
    stds = [best_per[p]["std_rms"] for p in pdes]
    colors = [PDE_COLORS[p] for p in pdes]

    bars = ax.bar(
        xs, ys, color=colors, edgecolor="#1f2937", linewidth=1.0,
        yerr=stds, capsize=5, error_kw={"ecolor": "#1f2937"},
    )

    # Annotate
    for i, p in enumerate(pdes):
        b = best_per[p]
        ax.text(
            i, b["mean_rms"] * 2,
            f"{b['mean_rms']:.1e}\nH={b['hidden']}\nN={b['n_colloc']:,}",
            ha="center", fontsize=9, fontweight="bold",
        )

    ax.set_yscale("log")
    ax.set_ylim(1e-11, 1)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([
        f"{p.capitalize()}\n({data[p]['method']})" for p in pdes
    ])
    ax.set_ylabel("Best mean RMS (lower is better)")
    ax.set_title(
        "4-PDE hard-constraint: best accuracy reached on L4 GPU",
        fontsize=12, pad=15,
    )
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
    else:
        src = _find_latest()

    data = json.loads(src.read_text())
    print(f"Reading {src}")
    print()

    out_dir = REPO / "docs" / "images"
    plot_per_pde(data, out_dir / "four_pde_scaling.png")
    plot_best_rms(data, out_dir / "four_pde_best_rms.png")

    # Summary table
    print()
    print(f"{'PDE':<14s} {'method':<7s} {'best H':>7s} {'best N':>8s} {'best RMS':>12s} {'wall/seed':>11s}")
    print("-" * 70)
    for pde, payload in data.items():
        recs = payload["records"]
        b = min(recs, key=lambda r: r["mean_rms"])
        print(
            f"{pde:<14s} {payload['method']:<7s} "
            f"{b['hidden']:>7d} {b['n_colloc']:>8d} "
            f"{b['mean_rms']:>12.4e} {b['mean_wall_sec']:>9.1f}s"
        )


if __name__ == "__main__":
    main()
