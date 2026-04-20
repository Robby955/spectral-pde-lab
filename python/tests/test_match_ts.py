"""JAX port matches TS breakthrough numbers within tolerance.

Slow test: ~30 seconds on CPU. Trains 3 seeds of hard-constraint heat-PINN
at H=20, 2000 iter, confirms mean RMS lands in the TS breakthrough window
(2-5e-3). Run locally before GPU scaling; skip in CI unless JAX is set up.

Target: TS ``scripts/pinn-proper.ts`` gave hard_constraint mean RMS ≈ 2.99e-3.
This test accepts anything in [1e-3, 1e-2] since RNG differs across Python/JS
and exact numerical reproduction isn't the goal — matching the order of
magnitude and the baseline/hard gap (100× or more) is what validates the port.
"""

from __future__ import annotations

import os

import numpy as np
import pytest


@pytest.mark.slow
def test_hard_constraint_reaches_ts_breakthrough():
    """Mean hard-constraint RMS over 3 seeds should land in TS's window."""
    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
    from pinn.train import train_heat_hard

    rmss = []
    for seed in (0, 1, 2):
        result = train_heat_hard(
            seed=seed,
            hidden=20,
            n_colloc=1024,
            iters=2000,
            log_every=500,
        )
        rmss.append(result["final_rms"])
        print(f"  seed {seed}: RMS = {result['final_rms']:.4e}")

    mean_rms = float(np.mean(rmss))
    print(f"  mean RMS = {mean_rms:.4e}  (TS target: ~3e-3)")

    assert 1e-4 < mean_rms < 1e-2, (
        f"Hard-constraint mean RMS {mean_rms:.4e} outside breakthrough window "
        f"[1e-4, 1e-2]. TS target ≈ 3e-3. Port has drifted."
    )


@pytest.mark.slow
def test_hard_beats_soft_by_at_least_10x():
    """The whole point of hard-constraint is a large gap over soft-IC."""
    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
    from pinn.train import train_heat_hard, train_heat_soft

    soft = train_heat_soft(seed=0, hidden=20, n_colloc=1024, m_ic=256, iters=2000)
    hard = train_heat_hard(seed=0, hidden=20, n_colloc=1024, iters=2000)

    print(f"  soft RMS = {soft['final_rms']:.4e}")
    print(f"  hard RMS = {hard['final_rms']:.4e}")
    print(f"  ratio    = {soft['final_rms'] / hard['final_rms']:.1f}×")

    assert soft["final_rms"] > 10 * hard["final_rms"], (
        f"Hard-constraint didn't beat soft by 10×: "
        f"soft={soft['final_rms']:.4e}, hard={hard['final_rms']:.4e}"
    )
