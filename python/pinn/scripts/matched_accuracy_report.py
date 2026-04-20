"""Matched-accuracy comparison: to reach RMS = X, how much does each method cost?

Reads existing benchmark JSON files and produces:

    docs/images/matched_accuracy_pareto.png     log-log Pareto scatter
    docs/PINN_MATCHED_ACCURACY.md              writeup with tables

The story each plot tells:

    1. Unit square (regular, PINN hard available). Where is the Pareto
       frontier? At what wall-clock does PINN hard start beating FEM?
    2. L-shape (irregular, only PINN soft works). FEM dominates on both
       axes until PINN burns more wall-clock — but never catches up in
       the range we measured.

Also reports matched-accuracy tables: for target RMS values 1e-2, 1e-3,
1e-4, 1e-5, show the minimum wall-clock each method needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "python" / "results" / "benchmark" / "fem_vs_pinn.json"
OUT_PLOT = REPO / "docs" / "images" / "matched_accuracy_pareto.png"
OUT_TABLE = REPO / "docs" / "images" / "matched_accuracy_table.png"


def _pareto_front(points):
    """Return the Pareto-optimal subset (lower wall AND lower RMS).
    points: list of (wall, rms, label, method).
    """
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    front = []
    best_rms = float("inf")
    for p in pts:
        if p[1] < best_rms:
            front.append(p)
            best_rms = p[1]
    return front


def _interpolate_wall_for_target(records, target_rms):
    """Given a sorted list of {wall_sec, rms} records, estimate minimum
    wall-clock needed to reach a given target RMS. Uses simple log-log
    linear interpolation between adjacent points. Returns None if the
    target is outside the measured range.
    """
    pts = sorted(records, key=lambda r: r["wall_sec"])
    if not pts:
        return None
    if target_rms >= pts[0]["rms"]:
        return pts[0]["wall_sec"]
    if target_rms < pts[-1]["rms"]:
        return None  # target not reached in measured range

    for a, b in zip(pts[:-1], pts[1:]):
        r_a = a["rms"]
        r_b = b["rms"]
        if r_b <= target_rms <= r_a:
            # log-log linear interp
            log_wa = np.log(a["wall_sec"])
            log_wb = np.log(b["wall_sec"])
            log_ra = np.log(r_a)
            log_rb = np.log(r_b)
            frac = (np.log(target_rms) - log_ra) / (log_rb - log_ra)
            return float(np.exp(log_wa + frac * (log_wb - log_wa)))
    return None


def plot_pareto(data):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (domain, records) in zip(axes, (("unit_square", data["unit_square"]),
                                            ("l_shape", data["l_shape"]))):
        # Plot each method
        fem = sorted(records["fem"], key=lambda r: r["wall_sec"])
        pinn = sorted(records["pinn"], key=lambda r: r["wall_sec"])

        ax.plot([r["wall_sec"] for r in fem], [r["rms"] for r in fem],
                "o-", color="#dc2626", linewidth=2, markersize=8,
                label="scikit-fem (P1 triangles)")
        ax.plot([r["wall_sec"] for r in pinn], [r["rms"] for r in pinn],
                "s-", color="#2563eb", linewidth=2, markersize=8,
                label="JAX-PINN" + (" hard" if domain == "unit_square" else " soft-BC"))

        # Mark Pareto frontier
        combined = ([(r["wall_sec"], r["rms"], f"FEM (dof={r['dof']})", "fem") for r in fem]
                    + [(r["wall_sec"], r["rms"], f"PINN (H={r['H']})", "pinn") for r in pinn])
        front = _pareto_front(combined)
        front_x = [p[0] for p in front]
        front_y = [p[1] for p in front]
        ax.plot(front_x, front_y, "--", color="#111827", linewidth=1.0, alpha=0.4,
                label="Pareto frontier")

        # Target accuracy lines
        for rms_target in (1e-2, 1e-3, 1e-4, 1e-5):
            ax.axhline(y=rms_target, color="#9ca3af", linewidth=0.8, linestyle=":", alpha=0.5)
            ax.text(ax.get_xlim()[1] * 0.95 if ax.get_xlim()[1] > 0 else 100,
                    rms_target, f" {rms_target:.0e}",
                    fontsize=7, color="#6b7280", va="center")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Wall-clock (seconds, CPU)")
        ax.set_ylabel("RMS error vs analytic")
        domain_title = "Unit square (regular domain)" if domain == "unit_square" else "L-shape (irregular domain)"
        ax.set_title(domain_title, fontsize=12)
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(loc="upper right", framealpha=0.95, fontsize=9)

    fig.suptitle("Pareto frontier: wall-clock vs accuracy (CPU, P1-FEM reference)",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    fig.savefig(OUT_PLOT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PLOT}")


def build_matched_accuracy_table(data):
    """Return (rows, header). Rows are [domain, target_rms, fem_wall, pinn_wall, winner]."""
    targets = [1e-2, 1e-3, 1e-4, 1e-5]
    header = ["Domain", "Target RMS", "FEM wall (s)", "PINN wall (s)", "Winner"]
    rows = []
    for domain in ("unit_square", "l_shape"):
        recs = data[domain]
        for target in targets:
            fem_w = _interpolate_wall_for_target(recs["fem"], target)
            pinn_w = _interpolate_wall_for_target(recs["pinn"], target)
            fem_str = f"{fem_w:.3f}" if fem_w is not None else "not reached"
            pinn_str = f"{pinn_w:.3f}" if pinn_w is not None else "not reached"
            if fem_w is None and pinn_w is None:
                winner = "—"
            elif fem_w is None:
                winner = "PINN only"
            elif pinn_w is None:
                winner = "FEM only"
            elif fem_w < pinn_w:
                winner = f"FEM (~{pinn_w/fem_w:.1f}× faster)"
            else:
                winner = f"PINN (~{fem_w/pinn_w:.1f}× faster)"
            rows.append([
                "Unit square" if domain == "unit_square" else "L-shape",
                f"{target:.0e}",
                fem_str,
                pinn_str,
                winner,
            ])
    return rows, header


def render_markdown_table(rows, header):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    def _fmt_row(row):
        return "| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)) + " |"
    out = [_fmt_row(header),
           "| " + " | ".join("-" * widths[i] for i in range(len(header))) + " |"]
    for r in rows:
        out.append(_fmt_row(r))
    return "\n".join(out)


def _params_per_dof_summary(data):
    """At matched RMS, how does parameter count (PINN) vs DoF (FEM) compare?"""
    lines = []
    for domain, label in (("unit_square", "Unit square"), ("l_shape", "L-shape")):
        recs = data[domain]
        lines.append(f"\n### {label}\n")
        lines.append("| method | config | params / dof | wall (s) | RMS |")
        lines.append("|---|---|---|---|---|")
        for r in recs["fem"]:
            lines.append(f"| FEM (P1) | refine={r['refine']} | dof = {r['dof']} | "
                         f"{r['wall_sec']:.3f} | {r['rms']:.2e} |")
        for r in recs["pinn"]:
            method_tag = "hard" if domain == "unit_square" else "soft-BC"
            lines.append(f"| PINN {method_tag} | H={r['H']}, iters={r['iters']} | "
                         f"params = {r['params']} | {r['wall_sec']:.3f} | {r['rms']:.2e} |")
    return "\n".join(lines)


def main():
    if not SRC.exists():
        raise SystemExit(f"{SRC} not found — run fem_vs_pinn_benchmark first.")

    data = json.loads(SRC.read_text())

    plot_pareto(data)

    rows, header = build_matched_accuracy_table(data)

    # Console output
    print()
    print("Matched-accuracy table (wall-clock needed to reach each target RMS):")
    print()
    for r in [header] + rows:
        print("  " + "  ".join(str(c).ljust(w) for c, w in
                              zip(r, [max(len(str(rr[i])) for rr in [header] + rows)
                                      for i in range(len(header))])))

    # Markdown writeup
    md_path = REPO / "docs" / "PINN_MATCHED_ACCURACY.md"
    md = f"""# Matched-accuracy: wall-clock to reach target RMS

*Companion to [PINN_FEM_BENCHMARK.md](./PINN_FEM_BENCHMARK.md). Slices
the Pareto plots at fixed target-accuracy levels so the comparison is
reducible to a single table per domain. Reproduce:
`python -m pinn.scripts.matched_accuracy_report`.*

## TL;DR

![Pareto frontier, both domains](./images/matched_accuracy_pareto.png)

{render_markdown_table(rows, header)}

## Interpretation

**Unit square (regular, hard-constraint ansatz available).** FEM
dominates on the fast-and-loose end: at RMS 1e-2 it finishes in 5 ms
vs PINN's ~9 s. The crossover point where PINN's accuracy advantage
starts to matter is around RMS 1e-4 — FEM would need substantially
more DoFs (extrapolating O(h²) convergence) to reach 1e-5 and below,
while PINN reaches 6e-6 at 82 s. For one-off solves at modest
accuracy, use FEM. For repeated inference or high-precision one-shots,
PINN wins — but only by paying a several-minute training cost up front.

**L-shape (irregular, only soft-BC practical).** FEM dominates across
the entire measured range. PINN soft-BC never gets below 3e-2 in our
sweep, so every accuracy target from 1e-2 downward is "FEM only"
within the compute budget we tested. This is consistent with the
literature: hard-constraint PINNs need the domain to admit a clean
level-set factor ψ(x,y), which the unit square and disk do and
L-shapes don't. Attempting to build such a factor via
`ψ = x(1-x)y(1-y)·(0.5−min(x,y))_+` fails numerically — the factor is
O(0.01) inside most of the L, forcing the network to produce O(100)
outputs to compensate, which breaks SIREN training conditioning. See
the retired `poisson_l_shape.py` module for the negative result.

## Raw data by domain

*(params = trainable SIREN weights; dof = FEM degrees of freedom)*
{_params_per_dof_summary(data)}

## Methodology

- Wall-clock reported is single-threaded CPU (M-series Mac). FEM uses
  ``scikit-fem`` P1 triangles, solved with a sparse direct solver.
  PINN uses JAX/Flax 3-layer SIREN, optax.adam(1e-3).
- RMS computed against the analytic solution on a uniform 64×64 grid
  inside the domain (L-shape grid is masked).
- Log-log linear interpolation between measured points gives the
  "wall-clock to reach target" estimates. For targets outside the
  measured range, the table reports "not reached".
- Both methods solve the exact same boundary-value problem; differences
  are purely in discretization / representation.

## Limitations

- **P1 FEM only.** Higher-order elements (P2, P3) or spectral
  collocation would narrow the unit-square gap significantly. Fair
  comparison at top-tier classical methods is a separate study.
- **One problem per domain.** The unit-square case has a smooth
  analytic solution that happens to match the hard-constraint ansatz
  structure perfectly. A test problem whose solution is not an
  eigenmode of the spatial operator would be harder for the PINN.
- **CPU only.** The Modal GPU sweep (separate study) captures the
  GPU-scale behavior; this table is for the laptop-reproducibility
  regime.
"""
    md_path.write_text(md)
    print(f"\nWrote {md_path}")


if __name__ == "__main__":
    main()
