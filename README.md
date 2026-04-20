# Spectral PDE Lab

Browser-native spectral solvers for classical PDE archetypes used in modern machine learning, with live neural approximator baselines and controlled failure-case diagnostics.

The project solves four canonical PDEs via exact Fourier multipliers on a 128x128 periodic grid, then trains small SIREN networks against ground truth in real time. The FFT, forward/backward passes, and Adam optimizer are implemented directly on `Float64Array`, with analytical gradients verified against finite differences.

The point is not to claim neural PDE solvers are bad. The point is to make the baseline visible.

**[Live demo](https://theorempath.com/topics/physics-informed-neural-networks)** · Part of [TheoremPath](https://theorempath.com)

![Heat equation: letter A diffusing with contour overlay, DC-centered Fourier spectrum, and log-scale energy decay](docs/screenshots/spectral-explorer-demo.gif)

## Repository scope

This repository is a source snapshot of the diagram code, technical
notes, screenshots, and Python comparison code behind the live
TheoremPath demos. It is not packaged as a standalone application
repository.

## What this makes visible

- **Exact spectral solutions** for heat, advection, Schrodinger, and Poisson on a periodic square grid
- **Live comparison** between exact solvers and a 1,200-parameter SIREN approximator
- **PINN failure modes** under controlled settings: spectral bias, loss imbalance, NTK conditioning, inverse-problem tradeoffs
- **Inspectable numerical pipeline** with hand-derived gradients verified against finite differences to 1e-4 relative tolerance

## Why this is different

Most PDE and PINN demos show static plots, hide the numerical machinery behind frameworks, or separate the exact solver from the learned approximation story.

This project keeps those pieces in one place. You can paint an initial condition, watch its Fourier-domain evolution, train a neural surrogate against exact ground truth, and inspect where the learned system breaks.

## Verification and limitations

The spectral solvers in this repo are exact for the selected linear equations on the chosen periodic discretization, where Fourier modes diagonalize the dynamics. This is not a claim of a universal PDE solver.

Benchmarks are reported for a fixed grid size (128x128), browser runtime, and single-threaded CPU. Absolute timings vary by machine and browser.

Discontinuous or sharp initial conditions can show expected spectral ringing (Gibbs phenomenon). That is a property of the representation, not evidence of solver error.

The PINN/SIREN demos are intentionally small and diagnostic. They illustrate optimization behavior, spectral bias, loss imbalance, NTK conditioning, and inverse-problem tradeoffs under controlled settings. They do not claim state-of-the-art learned PDE performance.

The loss-imbalance demo uses a finite-difference gradient surrogate for the PDE residual term, not exact second-order backpropagation. This is noted in the source.

When a result is labeled "exact," it refers to the spectral reference under the stated assumptions. When a result is labeled "learned," it refers to the network approximation under the stated architecture, seed, and training budget.

| Claim | How | Tolerance | File |
|---|---|---|---|
| Parseval identity | Radix-2 Cooley-Tukey FFT on Float64Array, compared pre/post transform | ~1e-15 | `heat-equation-2d.tsx` |
| Gradient correctness | Every analytical gradient checked against symmetric finite-difference | 1e-4 relative | `pinn-gradient-check.test.ts` |
| Spectral bias | SIREN vs ReLU on matched architecture (same width, depth, parameter count) | visual + RMS | `pinn-failure-zoo.tsx` |
| NTK eigenvalue gap | Online Gram matrix with Jacobi eigensolver, data-NTK vs PDE-NTK | gap visible within 30 steps | `ntk-spectrum-live.tsx` |
| Inverse problem crossover | FD and PINN on identical heat-source problem, sweep measurement count | crossover at ~12 sensors | `classical-vs-pinn-inverse.tsx` |

The gradient-check harness is included in
[`pinn-gradient-check.test.ts`](pinn-gradient-check.test.ts). The live
interactive version remains on TheoremPath.

## Design constraints

| Constraint | Reason |
|---|---|
| Client-side only | No server dependency; inspectable in browser DevTools |
| `Float64Array` pipeline | Parseval identity to 1e-15; Float32 FFTs lose 9 orders of precision |
| 128x128 periodic grid | Largest size that stays interactive at 60fps on main thread |
| No framework autograd | Every gradient is readable in source, not hidden behind a tape |
| Exact Fourier multipliers | One FFT per frame; no time-stepping error accumulates |
| SIREN with omega_0 = 30 | Avoids spectral bias that makes ReLU PINNs fail on high-frequency targets |

## Spectral solver demos

### Heat equation (parabolic)

Each Fourier mode decays as exp(-alpha * (2pi)^2 * |k|^2 * t). High frequencies die first.

| Letter A | Gaussian spot | Square pulse |
|---|---|---|
| ![](docs/screenshots/spectral-explorer-demo.gif) | ![](docs/screenshots/heat-spot.gif) | ![](docs/screenshots/heat-box.gif) |

| Twin peaks | Random noise |
|---|---|
| ![](docs/screenshots/heat-twin.gif) | ![](docs/screenshots/heat-noise.gif) |

### Advection (hyperbolic)

Pure phase rotation — the pattern translates with no shape change and no energy loss.

| Letter A | Gaussian spot | Random noise |
|---|---|---|
| ![](docs/screenshots/advection-letterA.gif) | ![](docs/screenshots/advection-spot.gif) | ![](docs/screenshots/advection-noise.gif) |

### Schrodinger (dispersive)

Each mode rotates at a rate proportional to its squared frequency. Localized initial conditions spread into interference patterns.

| Twin peaks | Letter A |
|---|---|
| ![](docs/screenshots/schrodinger-twin.gif) | ![](docs/screenshots/schrodinger-letterA.gif) |

| Pure mode | Random noise |
|---|---|
| ![](docs/screenshots/schrodinger-mode.gif) | ![](docs/screenshots/schrodinger-noise.gif) |

### Poisson (elliptic)

Steady-state: divides each Fourier coefficient by its squared wavenumber.

![Poisson solver cycling through all six initial conditions](docs/screenshots/poisson-noise.gif)

## Interactive features

### Paint your own initial condition

![Drawing heat sources by hand, then watching them diffuse](docs/screenshots/painting-demo.gif)

### Diffusivity parameter sweep

Same initial condition at fixed time. Sweeping diffusivity from 0.001 to 0.08 shows how the coefficient controls smoothing scale.

![Diffusivity sweep from sharp to fully smoothed](docs/screenshots/diffusivity-demo.gif)

## PINN failure analysis

### Failure Zoo

Three controlled demos of known PINN failure modes.

**Burgers shock** — Sweep viscosity from 1e-1 to 1e-3.5 and watch the smooth sinusoid steepen into a shock. The red trace is the PDE residual; it concentrates at the shock, dominating PINN loss gradients. This is the mechanism Krishnapriyan et al. (2021) identified.

![Burgers shock with viscosity slider and PDE residual](docs/screenshots/showcase-failure-zoo.gif)

**Spectral bias** — SIREN vs ReLU on matched architecture (same width, depth, parameter count). ReLU learns low frequencies first and stalls; SIREN captures high-frequency structure from the start.

![Spectral bias: SIREN vs ReLU training comparison](docs/screenshots/showcase-spectral-bias.gif)

**Loss imbalance** — PDE residual loss vs boundary loss compete during training. NTK-balanced weighting (Wang et al., 2022) reweights adaptively based on gradient norms. Note: this demo uses a finite-difference residual surrogate, not exact second-order autograd.

![Loss imbalance with NTK rebalancing](docs/screenshots/showcase-loss-imbalance.gif)

References: [Krishnapriyan et al., NeurIPS 2021](https://arxiv.org/abs/2109.01050); [Wang et al., 2022](https://arxiv.org/abs/2203.07404).

### NTK Spectrum

Live eigendecomposition of data-NTK and PDE-NTK Gram matrices. The spectral gap provides a useful lens on PINN trainability failures (Wang, Teng, Perdikaris, 2021). The gap is visible within 30 training steps.

![NTK eigenvalue decomposition](docs/screenshots/showcase-ntk-spectrum.gif)

### Classical vs PINN Inverse

Side-by-side finite-difference and PINN on an inverse heat-source problem. A slider controls measurement density. This is a 1D toy setup — the classical baseline is a grid search over a single scalar coefficient — but it shows where the tradeoff between data-driven and physics-constrained methods becomes visible. Crossover occurs at approximately 12 measurement points.

![Classical vs PINN inverse problem](docs/screenshots/showcase-inverse-problem.gif)

## Python experiments

The `python/` directory contains a separate PyTorch PINN package for
comparison.

## Keyboard shortcuts

| Key | Action |
|---|---|
| Space | Play / pause |
| R | Reset to t=0 |
| 1-4 | Switch PDE |
| C | Toggle contours |
| F | Fullscreen |

---

Built by [Robby Sneiderman](https://github.com/Robby955).
