"""Compare phase ansatz variants on a 2-mode Schrodinger IC.

Test problem: u_0 = sin(pi x) sin(pi y) + 0.5 * sin(2 pi x) sin(2 pi y).

The two modes rotate at different frequencies (2 pi^2 and 8 pi^2), so
the single-mode phase ansatz (right for the ground state only) can
only approximate one mode's phase velocity. The multi-mode phase
ansatz rotates each mode by its own frequency — we expect this to
beat single-mode phase by several orders of magnitude.

Writes JSON + PNG to python/results/schrodinger_multimode/.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import random

from pinn.networks import init_siren, siren_apply
from pinn.pdes import schrodinger_multimode as mm

SEEDS = (0, 1, 2)
HIDDEN = 20
ITERS = 2000
N_COLLOC = 1024
M_IC = 256
LR = 1e-3

MODES = mm.TWO_MODE


def _colloc(rng, n):
    k1, k2, k3 = random.split(rng, 3)
    x = random.uniform(k1, (n,))
    y = random.uniform(k2, (n,))
    t = random.uniform(k3, (n,)) * mm.T_MAX
    return jnp.stack([x, y, t], axis=-1)


def _ic(rng, m):
    k1, k2 = random.split(rng, 2)
    x = random.uniform(k1, (m,))
    y = random.uniform(k2, (m,))
    return jnp.stack([x, y], axis=-1)


def _make_soft_u(model):
    """Raw-network output as (uR, uI)."""
    def _u(model_, params, xyt):
        return siren_apply(model_, params, mm._to_net(xyt))

    return lambda _m, p, v: siren_apply(model, p, mm._to_net(v))


def _make_heatstyle_hard_u(modes):
    u0_fn = mm.multimode_u0(modes)

    def _u(model, params, xyt):
        x, y, t = xyt[0], xyt[1], xyt[2]
        f = siren_apply(model, params, mm._to_net(xyt))
        mult = t * mm._chi(x, y)
        uR = u0_fn(x, y) + mult * f[0]
        uI = mult * f[1]
        return jnp.stack([uR, uI])

    return _u


def run(method: str, seed: int) -> dict:
    rng = random.PRNGKey(seed)
    rng, init_rng = random.split(rng)
    model, params = init_siren(init_rng, hidden=HIDDEN, in_dim=3, out_dim=2)

    t0 = time.time()

    # Select ansatz
    if method == "soft":
        u_fn = _make_soft_u(model)
        needs_ic = True
        loss_fn = _build_soft_loss(u_fn, model)
    elif method == "hard":
        u_fn = _make_heatstyle_hard_u(MODES)
        needs_ic = False
        loss_fn = _build_hard_loss(u_fn, model)
    elif method == "phase_single":
        u_fn = mm.make_single_mode_phase_ansatz(MODES)
        needs_ic = False
        loss_fn = _build_hard_loss(u_fn, model)
    elif method == "phase_multi":
        u_fn = mm.make_multimode_phase_ansatz(MODES)
        needs_ic = False
        loss_fn = _build_hard_loss(u_fn, model)
    else:
        raise ValueError(method)

    eval_fn = jax.jit(mm.make_rms(u_fn, model, MODES))

    optimizer = optax.adam(LR)
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    for _ in range(ITERS):
        rng, k1, k2 = random.split(rng, 3)
        if needs_ic:
            batch = (_colloc(k1, N_COLLOC), _ic(k2, M_IC))
        else:
            batch = _colloc(k1, N_COLLOC)
        params, opt_state, _ = step(params, opt_state, batch)

    rms = float(eval_fn(params))
    wall = time.time() - t0
    return {"method": method, "seed": seed, "final_rms": rms, "wall_sec": wall}


def _build_hard_loss(u_fn, model):
    """Pure residual loss. ``u_fn`` is a closure (model, params, xyt) -> (uR, uI)."""
    from pinn.pdes.schrodinger_multimode import make_residual

    res_fn = make_residual(u_fn)

    def loss_fn(params, xyt_colloc):
        res = jax.vmap(lambda v: res_fn(model, params, v))(xyt_colloc)
        return jnp.mean(res**2)

    return loss_fn


def _build_soft_loss(u_fn, model):
    """Residual + IC penalty for a plain 2-head SIREN."""
    from pinn.pdes.schrodinger_multimode import make_residual

    res_fn = make_residual(u_fn)
    u0_fn = mm.multimode_u0(MODES)

    def loss_fn(params, batch):
        xyt, xy = batch
        res = jax.vmap(lambda v: res_fn(model, params, v))(xyt)
        loss_res = jnp.mean(res**2)

        def ic_pt(xy_pt):
            xyt0 = jnp.array([xy_pt[0], xy_pt[1], 0.0])
            u = u_fn(model, params, xyt0)
            err_R = u[0] - u0_fn(xy_pt[0], xy_pt[1])
            err_I = u[1]
            return err_R**2 + err_I**2

        loss_ic = jnp.mean(jax.vmap(ic_pt)(xy))
        return loss_res + 5.0 * loss_ic

    return loss_fn


def main():
    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
    print(f"JAX devices: {jax.devices()}")
    print(f"Modes: {list(MODES)}")
    print()

    records = []
    methods = ("soft", "hard", "phase_single", "phase_multi")
    for method in methods:
        for seed in SEEDS:
            r = run(method, seed)
            records.append(r)
            print(
                f"  {method:<14s} seed={seed}  "
                f"RMS={r['final_rms']:.4e}  ({r['wall_sec']:.1f}s)"
            )

    # Summary
    print()
    print("=" * 60)
    print(f"{'method':<16s} {'mean RMS':>12s} {'std':>12s} {'wall/seed':>12s}")
    print("-" * 60)
    summary = {}
    for method in methods:
        rmss = [r["final_rms"] for r in records if r["method"] == method]
        walls = [r["wall_sec"] for r in records if r["method"] == method]
        summary[method] = {
            "mean_rms": float(np.mean(rmss)),
            "std_rms": float(np.std(rmss)),
            "mean_wall_sec": float(np.mean(walls)),
        }
        print(
            f"{method:<16s} "
            f"{summary[method]['mean_rms']:>12.4e} "
            f"{summary[method]['std_rms']:>12.4e} "
            f"{summary[method]['mean_wall_sec']:>10.1f}s"
        )
    print("=" * 60)

    soft_rms = summary["soft"]["mean_rms"]
    print()
    print(f"{'method':<16s} {'mean RMS':>12s} {'gain vs soft':>16s}")
    print("-" * 50)
    for method in methods:
        r = summary[method]["mean_rms"]
        print(f"{method:<16s} {r:>12.4e} {soft_rms / r:>14.1f}×")

    REPO = Path(__file__).resolve().parents[3]
    out_dir = REPO / "python" / "results" / "schrodinger_multimode"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out_dir / f"run_{stamp}.json").write_text(
        json.dumps(
            {
                "config": {
                    "modes": [list(m) for m in MODES],
                    "seeds": list(SEEDS),
                    "hidden": HIDDEN,
                    "iters": ITERS,
                    "n_colloc": N_COLLOC,
                    "m_ic": M_IC,
                    "lr": LR,
                },
                "records": records,
                "summary": summary,
            },
            indent=2,
        )
    )
    print(f"\nWrote {out_dir / f'run_{stamp}.json'}")

    # Also write the latest run as a stable filename for plotting
    (out_dir / "latest.json").write_text((out_dir / f"run_{stamp}.json").read_text())


if __name__ == "__main__":
    main()
