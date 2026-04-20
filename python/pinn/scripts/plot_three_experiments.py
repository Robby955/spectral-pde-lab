"""Render plots + summary tables for the three follow-up experiments.

Reads the most-recent three_exp_*.json from results/scaling/ (or the
Modal volume via `modal volume get` if not yet local) and produces:

    docs/images/gp_comparison.png
    docs/images/burgers_comparison.png
    docs/images/loss_balanced_comparison.png

Plus prints a text summary suitable for copy-pasting into docs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO / "python" / "results" / "scaling"
OUT_DIR = REPO / "docs" / "images"


def _latest(prefix: str) -> Path:
    files = sorted(RESULTS_DIR.glob(f"{prefix}_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"No {prefix}_*.json found in {RESULTS_DIR}")
    return files[-1]


def plot_method_comparison(
    records: list[dict],
    methods: list[str],
    method_colors: dict[str, str],
    method_labels: dict[str, str],
    title: str,
    out_path: Path,
    ref_line: tuple[float, str] | None = None,
):
    """Grouped log-y line plot: one line per method, x = param count."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    n_values = sorted({r["n_colloc"] for r in records})

    for method in methods:
        for ni, N in enumerate(n_values):
            group = sorted(
                [r for r in records if r["method"] == method and r["n_colloc"] == N],
                key=lambda r: r["hidden"],
            )
            if not group:
                continue
            xs = [r["hidden"] for r in group]
            ys = [r["mean_rms"] for r in group]
            stds = [r["std_rms"] for r in group]
            lows = [max(1e-14, y - s) for y, s in zip(ys, stds)]
            highs = [y + s for y, s in zip(ys, stds)]
            color = method_colors[method]
            linestyle = ("-", "--", ":")[ni % 3]
            ax.plot(
                xs, ys, marker="o", color=color, linestyle=linestyle,
                linewidth=1.8, markersize=7,
                label=f"{method_labels[method]}, N={N:,}",
            )
            ax.fill_between(xs, lows, highs, color=color, alpha=0.12)

    if ref_line is not None:
        ref_y, ref_label = ref_line
        ax.axhline(y=ref_y, color="#94a3b8", linestyle=":", linewidth=1)
        ax.text(ax.get_xlim()[1] * 0.9 if ax.get_xlim()[1] > 0 else 100,
                ref_y, f" {ref_label}", fontsize=8, color="#64748b", va="bottom")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("hidden width H")
    ax.set_ylabel("mean RMS (3 seeds)")
    ax.set_title(title, fontsize=12)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.9, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def process_gp():
    src = _latest("three_exp_gp")
    data = json.loads(src.read_text())
    records = data["records"]

    colors = {"soft": "#94a3b8", "hard": "#fb923c", "phase": "#22c55e"}
    labels = {
        "soft": "Soft (no ansatz)",
        "hard": "Heat-style hard (IC only)",
        "phase": "Phase-anchored (linear backbone)",
    }
    plot_method_comparison(
        records, ["soft", "hard", "phase"], colors, labels,
        "Gross-Pitaevskii (nonlinear Schrödinger, g=1.0): does phase ansatz still win?",
        OUT_DIR / "gp_comparison.png",
    )

    print()
    print("=== GROSS-PITAEVSKII ===")
    for method in ("soft", "hard", "phase"):
        recs = [r for r in records if r["method"] == method]
        if recs:
            b = min(recs, key=lambda r: r["mean_rms"])
            gain_soft = (min(r["mean_rms"] for r in records if r["method"] == "soft")
                         / b["mean_rms"]) if method != "soft" else 1.0
            print(
                f"  {method:<6s}  best H={b['hidden']:<4d} N={b['n_colloc']:<6d}  "
                f"RMS={b['mean_rms']:.4e} ± {b['std_rms']:.2e}  "
                f"gain_vs_soft={gain_soft:.1f}×"
            )


def process_burgers():
    src = _latest("three_exp_burgers")
    data = json.loads(src.read_text())
    records = data["records"]

    colors = {"soft": "#94a3b8", "hard": "#fb923c"}
    labels = {
        "soft": "Soft (residual + IC + BC penalty)",
        "hard": "IC-exact hard ansatz (u = u_0 + t·f)",
    }
    plot_method_comparison(
        records, ["soft", "hard"], colors, labels,
        "Burgers' equation (nu = 1/(100π)): PINN vs Cole-Hopf reference",
        OUT_DIR / "burgers_comparison.png",
    )

    print()
    print("=== BURGERS ===")
    for method in ("soft", "hard"):
        recs = [r for r in records if r["method"] == method]
        if recs:
            b = min(recs, key=lambda r: r["mean_rms"])
            print(
                f"  {method:<6s}  best H={b['hidden']:<4d} N={b['n_colloc']:<6d}  "
                f"RMS={b['mean_rms']:.4e} ± {b['std_rms']:.2e}  "
                f"wall={b['mean_wall_sec']:.1f}s/seed"
            )


def process_loss_balanced():
    src = _latest("three_exp_balanced")
    data = json.loads(src.read_text())
    records = data["records"]

    colors = {"soft_fixed": "#94a3b8", "soft_balanced": "#22c55e"}
    labels = {
        "soft_fixed": "Soft (fixed lam = 5)",
        "soft_balanced": "Soft (adaptive lam, Wang 2022)",
    }
    plot_method_comparison(
        records, ["soft_fixed", "soft_balanced"], colors, labels,
        "Heat soft-IC PINN: adaptive loss-balancing vs fixed lambda",
        OUT_DIR / "loss_balanced_comparison.png",
    )

    print()
    print("=== LOSS-BALANCED HEAT-PINN ===")
    for method in ("soft_fixed", "soft_balanced"):
        recs = [r for r in records if r["method"] == method]
        if recs:
            b = min(recs, key=lambda r: r["mean_rms"])
            mean_all_H = np.mean([r["mean_rms"] for r in recs])
            print(
                f"  {method:<14s}  best H={b['hidden']:<4d} N={b['n_colloc']:<6d}  "
                f"RMS={b['mean_rms']:.4e}  avg across all H: {mean_all_H:.4e}"
            )


def main():
    args = sys.argv[1:] or ["gp", "burgers", "balanced"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if "gp" in args:
        try:
            process_gp()
        except SystemExit as e:
            print(f"(skipped GP: {e})")
    if "burgers" in args:
        try:
            process_burgers()
        except SystemExit as e:
            print(f"(skipped Burgers: {e})")
    if "balanced" in args:
        try:
            process_loss_balanced()
        except SystemExit as e:
            print(f"(skipped loss-balanced: {e})")


if __name__ == "__main__":
    main()
