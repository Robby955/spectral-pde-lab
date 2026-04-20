"""Classical FEM (scikit-fem) vs PINN on 2D Poisson: wall-clock / accuracy tradeoff.

Two domains:

1. Unit square [0,1]^2, smooth solution u = sin(pi x) sin(pi y).
   Simple, baseline comparison; both methods should converge well.

2. L-shape (unit square minus top-right quadrant) with smooth u that
   vanishes on the L boundary. Shows PINN handles irregular domain
   without mesh generation.

For FEM: P1 triangles, progressively refined meshes.
For PINN: the JAX hard-constraint trainer at varying H and iter counts.

Output:
   docs/images/fem_vs_pinn_poisson.png    log-log error vs wall-clock
   results/benchmark/fem_vs_pinn.json     raw numbers

Run with:
    python -m pinn.scripts.fem_vs_pinn_benchmark
    python -m pinn.scripts.fem_vs_pinn_benchmark --l-shape
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

# -------------------------------------------------------------------
# FEM (scikit-fem) reference
# -------------------------------------------------------------------

import skfem
from skfem.helpers import dot, grad
from skfem.models.poisson import unit_load


def fem_unit_square(refine_levels: int) -> tuple[float, float, int]:
    """P1 FEM on unit-square. Returns (rms_error, wall_sec, n_dof)."""
    t0 = time.time()
    mesh = skfem.MeshTri().refined(refine_levels)
    basis = skfem.Basis(mesh, skfem.ElementTriP1())

    @skfem.BilinearForm
    def laplace(u, v, _w):
        return dot(grad(u), grad(v))

    @skfem.LinearForm
    def load(v, w):
        x, y = w.x
        return 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y) * v

    K = laplace.assemble(basis)
    f = load.assemble(basis)
    # Zero Dirichlet on all edges of unit square
    D = basis.get_dofs()
    u = skfem.solve(*skfem.condense(K, f, D=D))
    wall = time.time() - t0

    # Evaluate on a uniform 64x64 eval grid via nearest-node interpolation
    eval_n = 64
    xs = np.linspace(0.5 / eval_n, 1 - 0.5 / eval_n, eval_n)
    ys = np.linspace(0.5 / eval_n, 1 - 0.5 / eval_n, eval_n)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.vstack([XX.ravel(), YY.ravel()])
    u_fem = basis.interpolator(u)(pts)
    u_true = np.sin(np.pi * XX) * np.sin(np.pi * YY)
    rms = float(np.sqrt(np.mean((u_fem.reshape(XX.shape) - u_true) ** 2)))
    return rms, wall, len(u)


def _l_shape_mesh(refine_levels: int):
    """Unit square minus top-right quadrant: 3 sub-squares of side 0.5."""
    # Build a mesh of the L-shape: take unit-square mesh, remove elements
    # centered in the top-right quadrant.
    mesh = skfem.MeshTri().refined(refine_levels + 1)  # +1 because we carve out
    centers = mesh.p[:, mesh.t].mean(axis=1)
    cx = centers[0]
    cy = centers[1]
    keep = ~((cx > 0.5) & (cy > 0.5))
    t_kept = mesh.t[:, keep]
    # Remove unreferenced points
    used = np.unique(t_kept)
    remap = -np.ones(mesh.p.shape[1], dtype=int)
    remap[used] = np.arange(len(used))
    p_new = mesh.p[:, used]
    t_new = remap[t_kept]
    return skfem.MeshTri(p_new, t_new)


def fem_l_shape(refine_levels: int) -> tuple[float, float, int]:
    """P1 FEM on L-shape with analytic u = sin(2 pi x) sin(2 pi y)."""
    t0 = time.time()
    mesh = _l_shape_mesh(refine_levels)
    basis = skfem.Basis(mesh, skfem.ElementTriP1())

    @skfem.BilinearForm
    def laplace(u, v, _w):
        return dot(grad(u), grad(v))

    @skfem.LinearForm
    def load(v, w):
        x, y = w.x
        return 8 * np.pi**2 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y) * v

    K = laplace.assemble(basis)
    f = load.assemble(basis)
    D = basis.get_dofs()
    u = skfem.solve(*skfem.condense(K, f, D=D))
    wall = time.time() - t0

    # Eval grid: only points strictly inside the L-shape (FEM can't interpolate
    # outside the mesh). Small nudge off the re-entrant corner avoids numerical
    # ambiguity about whether (0.5, 0.5) is in the domain.
    eval_n = 64
    xs = np.linspace(0.5 / eval_n, 1 - 0.5 / eval_n, eval_n)
    ys = np.linspace(0.5 / eval_n, 1 - 0.5 / eval_n, eval_n)
    XX, YY = np.meshgrid(xs, ys)
    in_l = ~((XX > 0.5 - 1e-6) & (YY > 0.5 - 1e-6))
    x_l = XX[in_l]
    y_l = YY[in_l]
    pts = np.vstack([x_l, y_l])
    u_fem = basis.interpolator(u)(pts)
    u_true = np.sin(2 * np.pi * x_l) * np.sin(2 * np.pi * y_l)
    err = u_fem - u_true
    rms = float(np.sqrt(np.mean(err**2)))
    return rms, wall, len(u)


# -------------------------------------------------------------------
# PINN (JAX hard-constraint) reference
# -------------------------------------------------------------------


def pinn_unit_square(hidden: int, iters: int, seed: int = 0) -> tuple[float, float, int]:
    """Hard-constraint PINN on unit square Poisson."""
    t0 = time.time()
    from pinn.train import train_poisson_hard
    from pinn.networks import count_params

    r = train_poisson_hard(
        seed=seed,
        hidden=hidden,
        n_colloc=2048,
        iters=iters,
        log_every=iters + 1,
    )
    wall = time.time() - t0
    n_params = count_params(r["params"])
    return float(r["final_rms"]), wall, n_params


def pinn_l_shape(hidden: int, iters: int, seed: int = 0) -> tuple[float, float, int]:
    """Soft-BC PINN on L-shape Poisson with u_true = sin(2 pi x) sin(2 pi y).

    Hard-constraint ansatz is awkward on the L-shape (needs a BC-vanishing
    factor valid on the notched boundary). Using soft BC here so the
    comparison to FEM is clean. This is a known weaker regime for PINN —
    part of the story.
    """
    import jax
    import jax.numpy as jnp
    import optax
    from jax import random
    from pinn.networks import count_params, init_siren, siren_apply

    t0 = time.time()
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=hidden, in_dim=2, out_dim=1)

    def u_pred(params, xy):
        x_net = 2.0 * xy[0] - 1.0
        y_net = 2.0 * xy[1] - 1.0
        return siren_apply(model, params, jnp.stack([x_net, y_net]))[0]

    def source(x, y):
        return 8.0 * jnp.pi * jnp.pi * jnp.sin(2 * jnp.pi * x) * jnp.sin(2 * jnp.pi * y)

    def residual(params, xy):
        hess = jax.hessian(lambda v: u_pred(params, v))(xy)
        lap = hess[0, 0] + hess[1, 1]
        return -lap - source(xy[0], xy[1])

    def loss_fn(params, batch):
        xy_c, xy_bc = batch
        res = jax.vmap(lambda v: residual(params, v))(xy_c)
        loss_res = jnp.mean(res**2)
        bc = jax.vmap(lambda v: u_pred(params, v))(xy_bc)
        loss_bc = jnp.mean(bc**2)
        return loss_res + 10.0 * loss_bc

    opt = optax.adam(1e-3)
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    def sample_colloc(k, n):
        k1, k2, k3 = random.split(k, 3)
        x = random.uniform(k1, (2 * n,))
        y = random.uniform(k2, (2 * n,))
        # Rejection: keep only points in L-shape
        keep = ~((x > 0.5) & (y > 0.5))
        x, y = x[keep][:n], y[keep][:n]
        return jnp.stack([x, y], axis=-1)

    def sample_bc(k, m):
        """Boundary of L-shape: 6 edges total (outer square minus top-right + notch edges)."""
        k1, k2 = random.split(k, 2)
        edge = random.randint(k1, (m,), 0, 6)
        s = random.uniform(k2, (m,))
        # 0: bottom y=0 x in [0,1]; 1: left x=0 y in [0,1]; 2: right x=1 y in [0,0.5]
        # 3: top y=1 x in [0,0.5]; 4: inner right x=0.5 y in [0.5,1]; 5: inner top y=0.5 x in [0.5,1]
        x = jnp.where(edge == 0, s,
              jnp.where(edge == 1, 0.0,
                jnp.where(edge == 2, 1.0,
                  jnp.where(edge == 3, 0.5 * s,
                    jnp.where(edge == 4, 0.5, 0.5 + 0.5 * s)))))
        y = jnp.where(edge == 0, 0.0,
              jnp.where(edge == 1, s,
                jnp.where(edge == 2, 0.5 * s,
                  jnp.where(edge == 3, 1.0,
                    jnp.where(edge == 4, 0.5 + 0.5 * s, 0.5)))))
        return jnp.stack([x, y], axis=-1)

    for it in range(iters):
        rng, k1, k2 = random.split(rng, 3)
        batch = (sample_colloc(k1, 1024), sample_bc(k2, 256))
        params, opt_state, _ = step(params, opt_state, batch)

    wall = time.time() - t0
    n_params = count_params(params)

    # Evaluate RMS on same 64x64 grid, L-shape only
    eval_n = 64
    xs = jnp.linspace(0.5 / eval_n, 1 - 0.5 / eval_n, eval_n)
    ys = jnp.linspace(0.5 / eval_n, 1 - 0.5 / eval_n, eval_n)
    XX, YY = jnp.meshgrid(xs, ys)
    pts = jnp.stack([XX.flatten(), YY.flatten()], axis=-1)
    u_pinn = jax.vmap(lambda v: u_pred(params, v))(pts).reshape(XX.shape)
    u_true = jnp.sin(2 * jnp.pi * XX) * jnp.sin(2 * jnp.pi * YY)
    in_l = ~((XX > 0.5) & (YY > 0.5))
    err = (u_pinn - u_true)[in_l]
    rms = float(jnp.sqrt(jnp.mean(err**2)))
    return rms, wall, n_params


# -------------------------------------------------------------------
# Benchmark driver
# -------------------------------------------------------------------


def benchmark_unit_square():
    print("\n=== Unit square, u = sin(pi x) sin(pi y) ===")
    records = {"fem": [], "pinn": []}

    for r in (2, 3, 4, 5, 6):
        rms, wall, dof = fem_unit_square(r)
        print(f"  FEM  refine={r}  dof={dof:<6d}  wall={wall:.2f}s  RMS={rms:.4e}")
        records["fem"].append({"refine": r, "dof": dof, "wall_sec": wall, "rms": rms})

    for H, iters in ((8, 1000), (12, 2000), (16, 4000), (20, 8000), (32, 4000)):
        rms, wall, params = pinn_unit_square(H, iters)
        print(f"  PINN H={H:<2d} iters={iters:<5d}  params={params:<5d}  wall={wall:.2f}s  RMS={rms:.4e}")
        records["pinn"].append({"H": H, "iters": iters, "params": params, "wall_sec": wall, "rms": rms})

    return records


def benchmark_l_shape():
    print("\n=== L-shape, u = sin(2 pi x) sin(2 pi y) ===")
    records = {"fem": [], "pinn": []}

    for r in (2, 3, 4, 5):
        rms, wall, dof = fem_l_shape(r)
        print(f"  FEM  refine={r}  dof={dof:<6d}  wall={wall:.2f}s  RMS={rms:.4e}")
        records["fem"].append({"refine": r, "dof": dof, "wall_sec": wall, "rms": rms})

    for H, iters in ((16, 2000), (20, 2000), (32, 4000), (64, 4000)):
        rms, wall, params = pinn_l_shape(H, iters)
        print(f"  PINN H={H:<2d} iters={iters:<5d}  params={params:<5d}  wall={wall:.2f}s  RMS={rms:.4e}")
        records["pinn"].append({"H": H, "iters": iters, "params": params, "wall_sec": wall, "rms": rms})

    return records


def plot_scatter(records: dict, domain_label: str, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.5))
    fem = records["fem"]
    pinn = records["pinn"]

    xs_f = [r["wall_sec"] for r in fem]
    ys_f = [r["rms"] for r in fem]
    xs_p = [r["wall_sec"] for r in pinn]
    ys_p = [r["rms"] for r in pinn]

    ax.plot(xs_f, ys_f, "o-", color="#ef4444", label="scikit-fem (P1)", linewidth=2, markersize=8)
    ax.plot(xs_p, ys_p, "s-", color="#3b82f6", label="JAX-PINN hard", linewidth=2, markersize=8)

    for r in fem:
        ax.annotate(f"dof={r['dof']}", (r["wall_sec"], r["rms"]),
                   textcoords="offset points", xytext=(6, -12), fontsize=7, color="#991b1b")
    for r in pinn:
        ax.annotate(f"H={r['H']}/it={r['iters']}", (r["wall_sec"], r["rms"]),
                   textcoords="offset points", xytext=(6, 6), fontsize=7, color="#1e40af")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wall-clock (seconds, CPU)")
    ax.set_ylabel("RMS error vs analytic solution")
    ax.set_title(f"FEM vs PINN on Poisson, {domain_label}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--l-shape", action="store_true", help="Run L-shape benchmark only")
    p.add_argument("--unit-square-only", action="store_true", help="Skip L-shape")
    args = p.parse_args()

    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

    REPO = Path(__file__).resolve().parents[3]
    out_json = REPO / "python" / "results" / "benchmark"
    out_json.mkdir(parents=True, exist_ok=True)
    out_plots = REPO / "docs" / "images"

    results = {}
    if not args.l_shape:
        results["unit_square"] = benchmark_unit_square()
        plot_scatter(results["unit_square"], "unit square", out_plots / "fem_vs_pinn_unit_square.png")
    if not args.unit_square_only:
        results["l_shape"] = benchmark_l_shape()
        plot_scatter(results["l_shape"], "L-shape (notched unit square)",
                     out_plots / "fem_vs_pinn_l_shape.png")

    (out_json / "fem_vs_pinn.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_json / 'fem_vs_pinn.json'}")


if __name__ == "__main__":
    main()
