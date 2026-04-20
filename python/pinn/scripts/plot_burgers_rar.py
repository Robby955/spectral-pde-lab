"""Plot Burgers RAR sweep: uniform vs residual-adaptive sampling."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "docs" / "images" / "burgers_rar.png"


def _latest():
    files = sorted(
        (REPO / "python" / "results" / "scaling").glob("burgers_rar_*.json"),
        key=lambda p: p.stat().st_mtime,
    )
    return files[-1]


def main():
    src = _latest()
    data = json.loads(src.read_text())
    records = data["records"]

    methods = ["uniform", "rar_g0.5", "rar_g1.0", "rar_g2.0"]
    labels = {
        "uniform": "Uniform sampling",
        "rar_g0.5": "RAR (γ = 0.5)",
        "rar_g1.0": "RAR (γ = 1.0)",
        "rar_g2.0": "RAR (γ = 2.0)",
    }
    colors = {
        "uniform": "#94a3b8",
        "rar_g0.5": "#86efac",
        "rar_g1.0": "#22c55e",
        "rar_g2.0": "#16a34a",
    }

    fig, ax = plt.subplots(figsize=(9, 5.5))
    hs = sorted({r["hidden"] for r in records})

    for method in methods:
        group = sorted(
            [r for r in records if r["method"] == method],
            key=lambda r: r["hidden"],
        )
        xs = [r["hidden"] for r in group]
        ys = [r["mean_rms"] for r in group]
        stds = [r["std_rms"] for r in group]
        lows = [max(1e-4, y - s) for y, s in zip(ys, stds)]
        highs = [y + s for y, s in zip(ys, stds)]
        ax.plot(xs, ys, "o-", color=colors[method], label=labels[method],
                linewidth=1.8, markersize=8)
        ax.fill_between(xs, lows, highs, color=colors[method], alpha=0.18)

    # Mark the SIREN-representation floor we observed
    ax.axhline(y=6.8e-2, color="#ef4444", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(
        max(hs) * 1.1, 6.8e-2,
        " SIREN floor ~6.8e-2",
        fontsize=9, color="#b91c1c", va="center",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("hidden width H", fontsize=11)
    ax.set_ylabel("mean RMS vs Cole-Hopf reference (3 seeds)", fontsize=11)
    ax.set_title(
        "Burgers RAR experiment: adaptive sampling doesn't move the floor",
        fontsize=12, pad=10,
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
