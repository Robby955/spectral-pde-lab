"""Plot the GP g-sweep: phase ansatz RMS vs nonlinearity strength g.

Reads results/scaling/gp_g_sweep_*.json (most-recent) and renders a
log-log plot of mean RMS (vs spectral reference) as a function of g,
one line per hidden width H.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "docs" / "images" / "gp_g_sweep.png"


def _latest_json():
    files = sorted(
        (REPO / "python" / "results" / "scaling").glob("gp_g_sweep_*.json"),
        key=lambda p: p.stat().st_mtime,
    )
    if not files:
        raise SystemExit("No gp_g_sweep_*.json found. Pull from Modal volume first.")
    return files[-1]


def main():
    src = _latest_json()
    data = json.loads(src.read_text())
    records = data["records"]
    print(f"Reading {src}\n")

    hs = sorted({r["hidden"] for r in records})

    fig, ax = plt.subplots(figsize=(9, 5.5))
    cmap = plt.get_cmap("plasma")
    colors = [cmap(i / max(1, len(hs) - 1)) for i in range(len(hs))]

    for color, H in zip(colors, hs):
        group = sorted(
            [r for r in records if r["hidden"] == H],
            key=lambda r: r["g"],
        )
        xs = [r["g"] for r in group]
        ys = [r["mean_rms"] for r in group]
        stds = [r["std_rms"] for r in group]
        lows = [max(1e-10, y - s) for y, s in zip(ys, stds)]
        highs = [y + s for y, s in zip(ys, stds)]
        ax.plot(xs, ys, "o-", color=color, label=f"H = {H}",
                linewidth=2, markersize=8)
        ax.fill_between(xs, lows, highs, color=color, alpha=0.15)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("nonlinearity strength g", fontsize=11)
    ax.set_ylabel("RMS vs Strang-split spectral reference", fontsize=11)
    ax.set_title(
        "Gross-Pitaevskii: phase-ansatz PINN accuracy vs nonlinearity",
        fontsize=12, pad=10,
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=10, framealpha=0.9)

    # Annotate each point with its g value
    for H, color in zip(hs, colors):
        group = sorted(
            [r for r in records if r["hidden"] == H],
            key=lambda r: r["g"],
        )
        for r in group:
            ax.annotate(
                f"{r['mean_rms']:.2e}",
                xy=(r["g"], r["mean_rms"]),
                xytext=(6, -2),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )

    fig.tight_layout()
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT}\n")

    # Text summary
    print(f"{'g':>5s} {'H':>4s} {'mean RMS':>12s} {'std':>12s}")
    print("-" * 45)
    for r in sorted(records, key=lambda r: (r["g"], r["hidden"])):
        print(f"{r['g']:>5.2f} {r['hidden']:>4d} {r['mean_rms']:>12.4e} {r['std_rms']:>12.4e}")


if __name__ == "__main__":
    main()
