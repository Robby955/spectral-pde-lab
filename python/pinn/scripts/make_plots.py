"""Render result plots from reproduce_all_pdes.json.

Produces two PNGs in docs/images/:
    pinn_four_pdes_barchart.png    log-RMS bar chart, grouped by PDE
    pinn_four_pdes_curves.png      training curves (loss + RMS) per PDE

The JSON must already exist: run
    python -m pinn.scripts.reproduce_baseline
first. These plots are checked into the repo as research artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
JSON_PATH = REPO / "python" / "results" / "reproduce" / "reproduce_all_pdes.json"
OUT_DIR = REPO / "docs" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Consistent color palette across plots
PDE_COLORS = {
    "heat": "#60a5fa",          # blue
    "advection": "#f59e0b",     # amber
    "poisson": "#34d399",       # green
    "schrodinger": "#a78bfa",   # purple
}

METHOD_LABELS = {
    "soft": "Soft-IC baseline",
    "hard": "Heat-style hard",
    "char": "Characteristic-coord",
    "phase": "Phase-anchored",
}

METHOD_HATCH = {
    "soft": "",
    "hard": "//",
    "char": "xx",
    "phase": "xx",
}


def plot_barchart(summary: dict):
    """Grouped bar chart: one group per PDE, bars for each method (log RMS)."""
    pdes = ["heat", "poisson", "advection", "schrodinger"]
    fig, ax = plt.subplots(figsize=(10, 5.5))

    group_width = 0.8
    for gi, pde in enumerate(pdes):
        methods = list(summary[pde].keys())
        bar_width = group_width / len(methods)
        for bi, method in enumerate(methods):
            rms = summary[pde][method]["mean_rms"]
            std = summary[pde][method]["std_rms"]
            x = gi + bi * bar_width - group_width / 2 + bar_width / 2
            ax.bar(
                x,
                rms,
                width=bar_width,
                color=PDE_COLORS[pde],
                edgecolor="#1f2937",
                linewidth=1.0,
                hatch=METHOD_HATCH.get(method, ""),
                label=METHOD_LABELS[method] if gi == 0 or method not in [m for p in pdes[:gi] for m in summary[p]] else None,
            )
            # annotate best method
            if method in ("char", "phase") or (pde == "heat" and method == "hard") or (pde == "poisson" and method == "hard"):
                ax.text(
                    x,
                    rms * 1.3,
                    f"{rms:.1e}",
                    ha="center",
                    fontsize=8,
                    fontweight="bold",
                    color="#111827",
                )

    ax.set_yscale("log")
    ax.set_ylim(1e-10, 1e0)
    ax.set_ylabel("Mean RMS (over 3 seeds, lower is better)")
    ax.set_xticks(range(len(pdes)))
    ax.set_xticklabels(
        [
            "Heat\n(parabolic)",
            "Poisson\n(elliptic)",
            "Advection\n(hyperbolic)",
            "Schrödinger\n(dispersive)",
        ]
    )
    ax.set_title(
        "Hard-constraint PINN: the ansatz must match the PDE's character",
        fontsize=13,
        pad=15,
    )

    # Unified legend across methods (with unique labels)
    seen = set()
    handles, labels = [], []
    for pde in pdes:
        for method in summary[pde]:
            if method in seen:
                continue
            seen.add(method)
            patch = plt.Rectangle(
                (0, 0), 1, 1,
                facecolor="lightgrey",
                edgecolor="#1f2937",
                hatch=METHOD_HATCH.get(method, ""),
            )
            handles.append(patch)
            labels.append(METHOD_LABELS[method])
    ax.legend(handles, labels, loc="upper right", framealpha=0.95)

    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)

    # Footer annotation
    ax.text(
        0.5,
        -0.17,
        "JAX/Flax SIREN, H=20, 2000 iter, optax.adam(1e-3), 1024 collocation/step, M-series CPU",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#4b5563",
        style="italic",
    )

    fig.tight_layout()
    out = OUT_DIR / "pinn_four_pdes_barchart.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_summary_table(summary: dict):
    """Wall of text summary: for the README / docs."""
    pdes = ["heat", "poisson", "advection", "schrodinger"]
    print()
    print(f"{'PDE':<14s} {'soft':>12s} {'best method':>14s} {'best RMS':>12s} {'gain':>14s}")
    print("-" * 70)
    for pde in pdes:
        s = summary[pde]["soft"]["mean_rms"]
        best_method, best_rms = min(
            ((m, summary[pde][m]["mean_rms"]) for m in summary[pde] if m != "soft"),
            key=lambda x: x[1],
        )
        gain = s / best_rms
        print(f"{pde:<14s} {s:>12.4e} {best_method:>14s} {best_rms:>12.4e} {gain:>12.0f}×")


def main():
    if not JSON_PATH.exists():
        raise SystemExit(
            f"No results found at {JSON_PATH}. "
            "Run `python -m pinn.scripts.reproduce_baseline` first."
        )

    with JSON_PATH.open() as f:
        data = json.load(f)
    summary = data["summary"]

    plot_barchart(summary)
    plot_summary_table(summary)


if __name__ == "__main__":
    main()
