# Verification and Limitations

## Exactness scope

The spectral solvers in this repo are exact for the selected linear equations on the chosen periodic discretization, where Fourier modes diagonalize the dynamics. Specifically:

- **Heat**: each mode decays as exp(-alpha * (2pi)^2 * |k|^2 * t)
- **Advection**: each mode shifts phase as exp(-i * 2pi * (k . v) * t)
- **Schrodinger**: each mode rotates as exp(-i * (2pi)^2 * |k|^2 * t)
- **Poisson**: each mode divides by (2pi)^2 * |k|^2 (zero mode excluded)

These are exact because the equations are linear, constant-coefficient, and the domain is periodic — the Fourier basis diagonalizes the spatial operator. The solution is computed in one FFT per frame with no time-stepping discretization error.

## What "exact" does not mean

This is not a general-purpose PDE solver. The following are outside scope:

- Non-periodic boundary conditions (Dirichlet, Neumann, open)
- Variable-coefficient or nonlinear PDEs (except the Burgers demo, which uses finite differences)
- Non-rectangular or irregular geometry
- Shocks, discontinuities, or stiff regimes (except as failure-mode illustrations)
- Multi-scale or turbulent flows

## Numerical precision

- **FFT**: Radix-2 Cooley-Tukey on Float64Array. Parseval identity residual ~1e-15.
- **Gradients**: Every analytical gradient in the PINN pipeline is checked against symmetric finite differences to 1e-4 relative tolerance.
- **Spectral ringing**: Discontinuous initial conditions (e.g., the square pulse) show Gibbs phenomenon. This is a property of the Fourier representation, not a solver bug.

## PINN demo limitations

The PINN/SIREN demos are intentionally small and diagnostic:

- **Supervised fit on the main page**: The neural approximator on the spectral explorer page is trained in supervised mode against the exact solver output. It is not a true PDE-residual PINN.
- **Loss imbalance demo**: Uses a finite-difference gradient surrogate for the PDE residual term, not exact second-order backpropagation through the network. This is noted in the source code.
- **Inverse problem**: 1D toy setup. The classical baseline is a grid search over a single scalar coefficient. This demonstrates where the tradeoff becomes visible, not production inverse-PDE capability.
- **Stochastic initialization**: Network weights are initialized with Math.random(), so convergence behavior varies slightly across page reloads.

## Timing

All benchmarks are single-threaded JavaScript on the browser main thread. Reported timings are for a specific machine and browser; they will vary on different hardware. The 128x128 grid size is chosen as the largest that stays interactive at ~60fps.
