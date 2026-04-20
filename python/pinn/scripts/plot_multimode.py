"""Plot the multi-mode Schrodinger comparison. Reads latest.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "python" / "results" / "schrodinger_multimode" / "latest.json"
OUT = REPO / "docs" / "images" / "schrodinger_multimode.png"


METHOD_LABEL = {
    "soft": "Soft-IC\n(no ansatz)",
    "hard": "Heat-style hard\n(IC only, no phase)",
    "phase_single": "Single-mode phase\n(ground state only)",
    "phase_multi": "Multi-mode phase\n(all eigenmodes)",
}
METHOD_COLOR = {
    "soft": "#94a3b8",
    "hard": "#fb923c",
    "phase_single": "#facc15",
    "phase_multi": "#22c55e",
}


def main():
    if not SRC.exists():
        raise SystemExit(f"{SRC} not found — run the study script first.")

    data = json.loads(SRC.read_text())
    summary = data["summary"]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    methods = ["soft", "hard", "phase_single", "phase_multi"]
    xs = range(len(methods))
    ys = [summary[m]["mean_rms"] for m in methods]
    errs = [summary[m]["std_rms"] for m in methods]

    bars = ax.bar(
        xs,
        ys,
        color=[METHOD_COLOR[m] for m in methods],
        edgecolor="#1f2937",
        linewidth=1.2,
        yerr=errs,
        capsize=5,
        error_kw={"ecolor": "#1f2937", "elinewidth": 1.2},
    )
    for bar, y in zip(bars, ys):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y * 1.4,
            f"{y:.1e}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_yscale("log")
    ax.set_ylim(1e-8, 2e0)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([METHOD_LABEL[m] for m in methods], fontsize=9)
    ax.set_ylabel("Mean RMS (over 3 seeds, lower is better)")
    ax.set_title(
        "Schrödinger with 2-eigenmode IC: the ansatz must rotate each mode\n"
        r"$u_0 = \sin(\pi x)\sin(\pi y) + 0.5\,\sin(2\pi x)\sin(2\pi y)$",
        fontsize=12,
        pad=15,
    )
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)

    # Annotation: gain vs soft
    soft_rms = summary["soft"]["mean_rms"]
    for i, m in enumerate(methods):
        gain = soft_rms / summary[m]["mean_rms"]
        ax.text(
            i,
            5e-8,
            f"gain: {gain:.0f}×" if gain >= 10 else f"gain: {gain:.1f}×",
            ha="center",
            fontsize=9,
            color="#111827",
            fontweight="bold",
        )

    ax.text(
        0.5,
        -0.19,
        "JAX/Flax 2-head SIREN, H=20, 2000 iter, optax.adam(1e-3), 1024 collocation/step",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#4b5563",
        style="italic",
    )

    fig.tight_layout()
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
