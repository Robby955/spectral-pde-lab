# In-Browser PINN Methods

Technical notes for the spectral PDE explorer and the four in-browser
PINN demonstrations on the [Physics-Informed Neural Networks](https://theorempath.com/topics/physics-informed-neural-networks)
topic page.

**Author.** Robby Sneiderman ([@Robby955](https://github.com/Robby955)).
April 2026. MIT-licensed.

**Status.** Technical note describing the live demos and the source
files behind them. Every formula below is implemented in
[`src/components/diagrams/heat-equation-2d.tsx`](../src/components/diagrams/heat-equation-2d.tsx)
and every gradient is numerically verified against finite-difference
ground truth in [`pinn-gradient-check.test.ts`](../pinn-gradient-check.test.ts).

## 1. What the explorer solves exactly

The spectral solver treats four classical linear PDEs on the periodic
square $[0,1]^2$ as Fourier multipliers. Let
$\hat u(\mathbf k, t) = \mathcal F\{u\}(\mathbf k, t)$ where
$\mathbf k = (k_x, k_y)$ ranges over the discrete dual lattice
$\{-N/2, \dots, N/2 - 1\}^2$ with $N = 128$. For each archetype the
time-$t$ solution is:

$$
\begin{aligned}
\text{Heat}       &: \quad \hat u(\mathbf k, t) = \hat u(\mathbf k, 0)\, e^{-\alpha\,(2\pi)^2 |\mathbf k|^2 t}\\
\text{Advection}  &: \quad \hat u(\mathbf k, t) = \hat u(\mathbf k, 0)\, e^{-i\,2\pi\,(\mathbf k \cdot \mathbf v)\, t}\\
\text{Schr\"odinger} &: \quad \hat u(\mathbf k, t) = \hat u(\mathbf k, 0)\, e^{-i\,(2\pi)^2 |\mathbf k|^2 t}\\
\text{Poisson}    &: \quad \hat u(\mathbf k) = \frac{\hat f(\mathbf k)}{4\pi^2 |\mathbf k|^2}, \qquad \hat u(0) = 0
\end{aligned}
$$

Because each propagator is diagonal in the Fourier basis, one pointwise
multiply plus one inverse FFT yields the exact solution at any
requested time. There is no time-stepping and no numerical-diffusion
artefact.

The FFT itself is a hand-rolled iterative radix-2 Cooley-Tukey
implementation on `Float64Array` pairs with precomputed twiddle
factors. It runs in $O(N^2 \log N)$ real operations per 2D transform
and completes a round trip (forward + inverse) in under 1 ms at
$N = 128$ on consumer laptops.

**Numerical validation.** The component's HUD displays the Parseval
identity residual
$\big|\|u\|_2^2 - \|\hat u\|_2^2 / N^2\big| \Big/ \|u\|_2^2$
live. It holds at machine precision ($\sim 10^{-15}$) for every
initial condition. This is the classical sanity check — any
implementation error in the FFT or its scaling conventions would show
up as an error far above $10^{-10}$.

## 2. SIREN: the neural network class

The PINN portion uses SIREN (sinusoidal representation network,
[Sitzmann et al. 2020, arXiv:2006.09661](https://arxiv.org/abs/2006.09661))
in two flavours:

- **2D-input, 1D-output** SIREN for supervised implicit-neural-rep
  fitting and for the Poisson residual (which needs only spatial
  derivatives). Architecture $2 \to 24 \to 24 \to 1$ with
  $\omega_0 = 30$. Initialization matches Sitzmann: first layer
  uniform in $[-1, 1]$, subsequent layers uniform in
  $[-\sqrt{6/H}/\omega_0,\, \sqrt{6/H}/\omega_0]$.

- **3D-input** SIREN ($3 \to 20 \to 20 \to 1$) for heat and advection.
  Adds a third input dimension for $t$. Same initialization scheme with
  $H = 20$.

- **3D-input, 2-head SIREN** ($3 \to 20 \to 20 \to 2$) for
  Schrödinger. The trunk is shared; two separate output heads produce
  the real and imaginary components of the wavefunction.

Plain ReLU networks are biased toward low-frequency components
([Rahaman et al. 2019](https://arxiv.org/abs/1806.08734),
[Tancik et al. 2020, arXiv:2006.10739](https://arxiv.org/abs/2006.10739)).
SIREN's sinusoidal activations remove that bias, which matters here
because the spectral solutions we are fitting have significant
high-frequency content. The *Spectral Bias* tab of the failure-zoo
visualizes this contrast directly against a matched ReLU MLP.

All forward and backward passes are hand-written JS operating on
`Float64Array` row-major weight buffers. No matrix library; no autograd.

## 3. Residual losses: analytical chain rule

### Coordinate conventions

The network reads inputs in $[-1, 1]^D$. The physical domain is
$[0, 1]^2$ in space and $[0, t_{\max}]$ in time. Linear change of
variables gives derivative scales:

$$\frac{\partial}{\partial x_\text{phys}} = 2 \frac{\partial}{\partial x_\text{net}}, \qquad \frac{\partial}{\partial t_\text{phys}} = \frac{2}{t_{\max}} \frac{\partial}{\partial t_\text{net}}.$$

So a network-space Laplacian must be scaled by $4$ to obtain the
physical Laplacian; a time derivative scales by $2 / t_{\max}$.

### Finite-difference stencils

For a 2nd-derivative Laplacian we use the standard 5-point stencil in
network-input coordinates:

$$\Delta_\text{net} u(x, y) \;\approx\; \frac{u(x+h, y) + u(x-h, y) + u(x, y+h) + u(x, y-h) - 4 u(x, y)}{h^2}.$$

For time, we use central differences:

$$\partial_t^\text{net} u(x, y, t) \;\approx\; \frac{u(x, y, t + h_t) - u(x, y, t - h_t)}{2 h_t}.$$

These are accurate to $O(h^2)$. The derivative estimates at each
collocation point cost at most 7 forward evaluations of the network
(center plus 6 stencil neighbours).

### Per-archetype residual and its gradient

For each archetype, the residual $r(\mathbf x, t)$ is a linear
combination of these finite-difference estimates. The squared loss is
$\mathcal L = r^2$ (or $|r|^2 + |\tilde r|^2$ for the complex case).
The gradient with respect to network parameters $\theta$ is computed by
the chain rule:

$$\frac{\partial \mathcal L}{\partial \theta} \;=\; 2 r \cdot \sum_{k=1}^{K} \left(\frac{\partial r}{\partial u_k}\right) \cdot \frac{\partial u_k}{\partial \theta}$$

where $u_k$ is the output of the network at the $k$-th stencil point
and $\partial r / \partial u_k$ is a constant determined by the stencil
coefficients and the physical-domain scaling.

For the **heat equation** $r = u_t - \alpha \Delta u$:

$$\frac{\partial r}{\partial u_\text{center}} = \frac{16\alpha}{h^2}, \qquad \frac{\partial r}{\partial u_\text{edge}} = -\frac{4\alpha}{h^2}, \qquad \frac{\partial r}{\partial u_{t_\pm}} = \pm\frac{1}{t_{\max} h_t}.$$

For **advection** $r = u_t + \mathbf v \cdot \nabla u$:

$$\frac{\partial r}{\partial u_{x_\pm}} = \pm\frac{v_x}{h}, \qquad \frac{\partial r}{\partial u_{y_\pm}} = \pm\frac{v_y}{h}, \qquad \frac{\partial r}{\partial u_{t_\pm}} = \pm\frac{1}{t_{\max} h_t}.$$

For **Poisson** $r = -\Delta u - f$:

$$\frac{\partial r}{\partial u_\text{center}} = \frac{16}{h^2}, \qquad \frac{\partial r}{\partial u_\text{edge}} = -\frac{4}{h^2}.$$

For **Schrödinger** $i u_t = -\Delta u$ with $u = u_r + i u_i$, the
two real-valued residuals are

$$r_\text{real} = -u_{i,t} + \Delta u_r, \qquad r_\text{imag} = u_{r,t} + \Delta u_i.$$

Each stencil point's contribution to the total loss
$\mathcal L = r_\text{real}^2 + r_\text{imag}^2$ goes through both
heads of the 2-output network. The shared-trunk backward pass sums the
head-specific gradients at the final hidden layer.

### Initial condition loss

At $t_\text{net} = -1$ (which corresponds to $t_\text{phys} = 0$) the
network is supervised on the spectral initial field $u_0(x, y)$ via a
standard MSE term, weighted 5× the residual weight. For Schrödinger
the imaginary head is supervised on zero at $t = 0$ (real-valued IC).

## 4. Gradient check

The chain-rule gradients above are implemented by hand in
`heatPinnBackpropResidual`, `heatPinnBackpropAdvectionResidual`,
`schrPinnBackpropResidual`, and `sirenBackpropPoissonResidual`. Each
function is unit-tested against a symmetric finite-difference estimate
of the loss with respect to each parameter:

$$\frac{\partial \mathcal L}{\partial \theta_i} \;\approx\; \frac{\mathcal L(\theta + \epsilon e_i) - \mathcal L(\theta - \epsilon e_i)}{2 \epsilon}.$$

A test is considered passing when

$$\frac{\big|\text{analytic} - \text{numerical}\big|}{\max(|\text{analytic}|,\, |\text{numerical}|,\, 10^{-12})} < 10^{-4}$$

for every parameter. This is the standard PINN gradient
check. See `pinn-gradient-check.test.ts` for the harness.

This is the main implementation sanity check: incorrect stencil
coefficients or physical-domain scaling show up immediately in the
finite-difference comparison.

## 5. Convergence behaviour (and why it is slow, honestly)

Unlike classical solvers, PINN residual training is a non-convex
optimization with a notoriously rugged loss landscape. For the
resolutions used here (20 collocation points per batch, 16 iterations
per 30 ms tick):

- **Heat equation** converges from random init to roughly $10^{-1}$
  RMS against the spectral ground truth within a few thousand
  iterations.
- **Advection** converges faster (first-order equation, simpler
  residual).
- **Schrödinger** is the hardest. The two-head architecture plus the
  oscillatory wavefunction produces high-variance gradients.
- **Poisson** converges cleanly because it is a linear algebraic
  problem in the coefficients of the network's Fourier-like basis;
  no time axis.

These are the correct magnitudes. The
[Wang-Teng-Perdikaris 2021 NTK analysis (arXiv:2001.04536)](https://arxiv.org/abs/2001.04536)
predicted exactly this brittle behaviour; the *NTK spectrum* panel on
the PINN page displays the spectral gap in real time.

**Will it ever reach $10^{-5}$ RMS?** Not in a browser, not with
$\sim 500$ parameters, and not with naive Adam. That would need
causal time weighting
([Wang-Sankaran-Perdikaris 2022, arXiv:2203.07404](https://arxiv.org/abs/2203.07404)),
adaptive collocation sampling, and a network with at least 10x the
parameters. The demo deliberately does not do those things so the
training dynamic is visible in its unvarnished form.

## 6. Research-direction hooks (speculative, humble)

These are plausible follow-up questions suggested by the current
implementation.

1. **Finite-sample generalization bounds for PINNs via
   Rademacher complexity.** The contraction inequality
   ([Maurer 2016](https://arxiv.org/abs/1508.04350)) composed with
   the derivative operator on a Barron-norm hypothesis class might
   give a sample-complexity bound on the PDE residual. The hard
   technical question is whether $\partial_x f_\theta$ has a
   Rademacher complexity controllable by $R_n(H)$. Cross-links to
   [Rademacher complexity](https://theorempath.com/topics/rademacher-complexity)
   and [concentration inequalities](https://theorempath.com/topics/concentration-inequalities)
   pages on TheoremPath.

2. **PINN scaling laws.** There is no Chinchilla-style joint fit
   across problem classes for PINNs. For a PDE whose solution lies in
   a Barron-norm class of complexity $\kappa$, is compute-optimal
   scaling determined by parameter count or by PDE conditioning?
   Cross-links to
   neural scaling laws.

3. **PINN-RLHF structural isomorphism.** I wrote this up as a
   standalone essay:
   reward hacking in RLHF and loss imbalance in PINNs share the same optimization pathology.
   Short version: both are proxy optimization under an implicit trust
   region; the NTK-balanced rescaling in PINN training is the PINN
   analogue of selecting $\beta$ from a KL budget in RLHF.

4. **Mechanistic-interpretability connection.** The NTK eigenvectors
   are literal directions in parameter space; the eigendecomposition
   displayed in the live view is a coarse spectral fingerprint of
   which directions are contested by which loss term. Projecting onto
   layer-restricted Gram matrices would give "which layer learned
   which part of the equation." I have not worked this out.

## 7. Bibliography

Primary sources cited in the demos and this document.

- Raissi, Perdikaris, Karniadakis. "Physics-informed neural networks."
  *J. Comput. Phys.* 378 (2019).
- Wang, Teng, Perdikaris. "When and why PINNs fail to train: a neural
  tangent kernel perspective." [arXiv:2001.04536](https://arxiv.org/abs/2001.04536).
- Krishnapriyan et al. "Characterizing possible failure modes in
  PINNs." NeurIPS 2021.
  [arXiv:2109.01050](https://arxiv.org/abs/2109.01050).
- Wang, Sankaran, Perdikaris. "Respecting causality is all you need
  for training PINNs."
  [arXiv:2203.07404](https://arxiv.org/abs/2203.07404).
- Sitzmann et al. "Implicit neural representations with periodic
  activation functions" (SIREN).
  [arXiv:2006.09661](https://arxiv.org/abs/2006.09661).
- Tancik et al. "Fourier features let networks learn high frequency
  functions in low dimensional domains." NeurIPS 2020.
  [arXiv:2006.10739](https://arxiv.org/abs/2006.10739).
- Lu, Pestourie et al. "PINNs with hard constraints for inverse
  design." [arXiv:2102.04626](https://arxiv.org/abs/2102.04626).
- Kharazmi, Zhang, Karniadakis. "Variational PINN (VPINN)."
  [arXiv:2003.00596](https://arxiv.org/abs/2003.00596).
- Yang, Meng, Karniadakis. "B-PINNs: Bayesian physics-informed neural
  networks." [arXiv:2003.06097](https://arxiv.org/abs/2003.06097).
- Maurer. "A vector-contraction inequality for Rademacher
  complexities." ALT 2016.
  [arXiv:1508.04350](https://arxiv.org/abs/1508.04350).

## 8. Source snapshot and live demo

This repository publishes the core diagram source, technical notes,
screenshots, and Python comparison code behind the live TheoremPath
demos. It is not packaged as a standalone application repository.

The interactive versions live at:

- [Physics-Informed Neural Networks](https://theorempath.com/topics/physics-informed-neural-networks)
- [PDE Fundamentals for ML](https://theorempath.com/topics/pde-fundamentals-for-ml)

For source inspection, start with:

- [`src/components/diagrams/heat-equation-2d.tsx`](../src/components/diagrams/heat-equation-2d.tsx)
- [`src/components/diagrams/pinn-failure-zoo.tsx`](../src/components/diagrams/pinn-failure-zoo.tsx)
- [`src/components/diagrams/ntk-spectrum-live.tsx`](../src/components/diagrams/ntk-spectrum-live.tsx)
- [`src/components/diagrams/classical-vs-pinn-inverse.tsx`](../src/components/diagrams/classical-vs-pinn-inverse.tsx)
- [`pinn-gradient-check.test.ts`](../pinn-gradient-check.test.ts)

The gradient-check harness is included here as source, but the
standalone frontend build scaffold is not part of this repository
snapshot.
