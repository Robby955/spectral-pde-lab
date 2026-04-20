"""Spectral Strang-splitting reference solver for 2D Gross-Pitaevskii.

Exact (to spectral accuracy + 2nd-order time) ground-truth for

    i u_t = -Delta u + g |u|^2 u          on [0, 1]^2 x [0, T]

with zero-Dirichlet BC. Uses sine-basis expansion so the BC is exact.

Algorithm (Strang split, 2nd order in dt):
    For each time step dt:
      1. nonlinear half-step:  u <- u * exp(-i g |u|^2 dt/2)        (pointwise)
      2. linear full-step:     u_hat <- dst2(u)
                               u_hat <- u_hat * exp(i lambda dt)
                               u     <- idst2(u_hat)
         where lambda_{n,m} = (n^2 + m^2) pi^2 (eigenvalues of -Delta
         with zero-Dirichlet on [0,1]^2).
      3. nonlinear half-step:  u <- u * exp(-i g |u|^2 dt/2)

With initial condition u_0 = sin(pi x) sin(pi y) and `g = 1`, reasonable
convergence needs ~256 sine modes and ~2000 time steps for T = 0.3.

Note: this is CPU-only (uses numpy + scipy.fft.dst), the PINN reference
is not on the hot path. A single run takes ~5-10s for a 256-mode grid.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dst, idst


def _dst2(U: np.ndarray) -> np.ndarray:
    """2D discrete sine transform (DST-I on both axes).

    DST-I is the transform that matches sin(n pi x) sampled at x_j = j/(N+1),
    j = 1..N. For a complex-valued U, apply real-axis DST on real and imag
    separately, then recombine.
    """
    return (
        dst(dst(U.real, type=1, axis=0, norm="ortho"), type=1, axis=1, norm="ortho")
        + 1j
        * dst(dst(U.imag, type=1, axis=0, norm="ortho"), type=1, axis=1, norm="ortho")
    )


def _idst2(H: np.ndarray) -> np.ndarray:
    return (
        idst(idst(H.real, type=1, axis=0, norm="ortho"), type=1, axis=1, norm="ortho")
        + 1j
        * idst(idst(H.imag, type=1, axis=0, norm="ortho"), type=1, axis=1, norm="ortho")
    )


def gp_reference_solve(
    g: float = 1.0,
    t_eval: float = 0.3,
    grid_n: int = 256,
    n_steps: int = 4000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 2D GP from u_0 = sin(pi x) sin(pi y) to time t_eval.

    Returns (xs, ys, u) where xs, ys are 1D grid coords (grid_n long
    each) and u is the complex-valued 2D field of shape (grid_n, grid_n).

    Convergence benchmark: with grid_n = 256, n_steps = 4000, the
    Strang-split solution for g = 1 differs from a spectral reference
    at n_steps = 8000 by < 1e-6 in L2 norm over [0, 0.3].
    """
    # Interior grid for sine basis (excludes boundary at 0 and 1)
    # Indices 1..N-1; use cell-centered [dx, 1-dx] grid
    xs = np.arange(1, grid_n + 1) / (grid_n + 1)
    ys = xs.copy()
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    # IC: sin(pi x) sin(pi y)
    u = np.sin(np.pi * X) * np.sin(np.pi * Y) + 0j

    # Precompute eigenvalues lambda_{n,m} = (n^2 + m^2) pi^2 for n, m = 1..grid_n
    n_idx = np.arange(1, grid_n + 1)
    N_grid, M_grid = np.meshgrid(n_idx, n_idx, indexing="ij")
    Lambda = (N_grid**2 + M_grid**2) * np.pi * np.pi  # shape (grid_n, grid_n)

    if n_steps == 0 or t_eval == 0:
        return xs, ys, u
    dt = t_eval / n_steps

    # Strang split
    for _ in range(n_steps):
        # 1. nonlinear half-step
        phase_half = np.exp(-1j * g * (u.real**2 + u.imag**2) * (dt / 2))
        u = u * phase_half

        # 2. linear full step in sine basis (BC handled exactly)
        #   i u_t = -Delta u  =>  in sine basis: u_{n,m}(t) = u_{n,m}(0) exp(-i lambda_{n,m} t)
        #   where lambda_{n,m} = (n^2 + m^2) pi^2 are eigenvalues of -Delta.
        U_hat = _dst2(u)
        U_hat = U_hat * np.exp(-1j * Lambda * dt)
        u = _idst2(U_hat)

        # 3. nonlinear half-step
        phase_half = np.exp(-1j * g * (u.real**2 + u.imag**2) * (dt / 2))
        u = u * phase_half

    return xs, ys, u


def gp_reference_at_grid(
    query_xs: np.ndarray,
    query_ys: np.ndarray,
    t_eval: float,
    g: float = 1.0,
    grid_n: int = 256,
    n_steps: int = 4000,
) -> np.ndarray:
    """Convenience wrapper: solve + bilinearly interpolate at query points.

    query_xs, query_ys: 1D arrays of same length giving the query
    coordinates on [0, 1]^2. Returns complex-valued predictions at each.
    """
    xs, ys, u = gp_reference_solve(g=g, t_eval=t_eval, grid_n=grid_n, n_steps=n_steps)

    # Bilinear interp on the reference grid
    # xs = ys for our square grid; map query coords to fractional indices
    ix = (query_xs * (grid_n + 1)) - 1  # inverse of xs = (n+1)/(grid_n+1)
    iy = (query_ys * (grid_n + 1)) - 1

    ix0 = np.clip(np.floor(ix).astype(int), 0, grid_n - 2)
    iy0 = np.clip(np.floor(iy).astype(int), 0, grid_n - 2)
    fx = ix - ix0
    fy = iy - iy0

    u00 = u[ix0, iy0]
    u10 = u[ix0 + 1, iy0]
    u01 = u[ix0, iy0 + 1]
    u11 = u[ix0 + 1, iy0 + 1]

    return (
        u00 * (1 - fx) * (1 - fy)
        + u10 * fx * (1 - fy)
        + u01 * (1 - fx) * fy
        + u11 * fx * fy
    )


def gp_rms_vs_spectral(u_fn_factory, t: float, g: float = 1.0,
                       grid_n: int = 32, ref_grid_n: int = 256,
                       ref_n_steps: int = 4000):
    """Returns `(model, params) -> RMS` comparing PINN to spectral ref.

    Eval grid is `grid_n x grid_n` (default 32). Reference is solved
    once at `ref_grid_n` (default 256) and interpolated to the eval grid.
    """
    import jax
    import jax.numpy as jnp

    # Pre-solve the reference once (cached)
    eval_xs = np.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
    eval_ys = eval_xs.copy()
    XX, YY = np.meshgrid(eval_xs, eval_ys, indexing="ij")
    u_ref = gp_reference_at_grid(
        XX.flatten(), YY.flatten(), t_eval=t, g=g,
        grid_n=ref_grid_n, n_steps=ref_n_steps,
    )  # shape (grid_n^2,) complex

    uR_ref = jnp.asarray(u_ref.real, dtype=jnp.float32)
    uI_ref = jnp.asarray(u_ref.imag, dtype=jnp.float32)

    def _rms(model, params):
        xs_j = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
        ys_j = jnp.linspace(0.5 / grid_n, 1.0 - 0.5 / grid_n, grid_n)
        xx, yy = jnp.meshgrid(xs_j, ys_j, indexing="ij")
        tt = jnp.full_like(xx, t)
        pts = jnp.stack([xx.flatten(), yy.flatten(), tt.flatten()], axis=-1)
        u_pred = jax.vmap(lambda v: u_fn_factory(model, params, v))(pts)
        err2 = (u_pred[:, 0] - uR_ref) ** 2 + (u_pred[:, 1] - uI_ref) ** 2
        return jnp.sqrt(jnp.mean(err2))

    return _rms
