"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  type SirenWeights,
  type HeatPinnNet,
  type SchrPinnNet,
  type AdamState,
  createSiren,
  sirenForward,
  sirenAccumulateGrad,
  sirenAdamStep,
  sirenBackpropPoissonResidual,
  createHeatPinnNet,
  heatPinnCountParams,
  heatPinnForward,
  heatPinnBackpropResidual,
  heatPinnBackpropAdvectionResidual,
  heatPinnBackpropIC,
  heatPinnAdamStep,
  createSchrPinnNet,
  schrPinnCountParams,
  schrPinnForward,
  schrPinnBackpropResidual,
  schrPinnBackpropIC,
  schrPinnAdamStep,
} from "@/lib/pinn/core";

function Tex({ tex, display = false }: { tex: string; display?: boolean }) {
  const html = useMemo(
    () =>
      katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
        strict: "ignore",
      }),
    [tex, display],
  );
  return <span dangerouslySetInnerHTML={{ __html: html }} />;
}

/**
 * Inline jargon-term with a hover definition. Renders as a dotted-underlined
 * span so readers know it's explainable; hover shows the `title` attribute
 * via native browser tooltip. Kept deliberately lightweight — no popper,
 * no portal, no external library. Good enough for a reference demo.
 */
function Term({
  children,
  title,
}: {
  children: React.ReactNode;
  title: string;
}) {
  return (
    <span
      title={title}
      className="cursor-help border-b border-dotted border-amber-400/50 text-amber-100"
    >
      {children}
    </span>
  );
}

const VALID_MODES: readonly PdeMode[] = [
  "heat",
  "advection",
  "schrodinger",
  "poisson",
] as const;
const VALID_ICS: readonly InitialCondition[] = [
  "gaussian",
  "sharp-square",
  "twin-peaks",
  "letter-a",
  "pure-mode",
  "noise",
] as const;

type StateSnap = {
  mode: PdeMode;
  ic: InitialCondition;
  modeKx: number;
  modeKy: number;
  alpha: number;
  t: number;
};

function readStateFromURL(): StateSnap {
  const fallback: StateSnap = {
    mode: "heat",
    ic: "letter-a",
    modeKx: 4,
    modeKy: 3,
    alpha: 0.015,
    t: 0.05,
  };
  if (typeof window === "undefined") return fallback;
  const params = new URLSearchParams(window.location.search);
  const pick = <T extends string>(
    key: string,
    allowed: readonly T[],
    def: T,
  ): T => {
    const v = params.get(key);
    return v && (allowed as readonly string[]).includes(v) ? (v as T) : def;
  };
  const num = (key: string, lo: number, hi: number, def: number): number => {
    const v = params.get(key);
    if (!v) return def;
    const p = parseFloat(v);
    if (!Number.isFinite(p)) return def;
    return Math.max(lo, Math.min(hi, p));
  };
  return {
    mode: pick("mode", VALID_MODES, fallback.mode),
    ic: pick("ic", VALID_ICS, fallback.ic),
    modeKx: Math.round(num("kx", 0, 16, fallback.modeKx)),
    modeKy: Math.round(num("ky", 0, 16, fallback.modeKy)),
    alpha: num("alpha", 0.001, 0.08, fallback.alpha),
    t: num("t", -0.05, 1, fallback.t),
  };
}

function buildShareURL(snap: StateSnap): string {
  if (typeof window === "undefined") return "";
  const url = new URL(window.location.href);
  const p = url.searchParams;
  p.set("mode", snap.mode);
  p.set("ic", snap.ic);
  p.set("alpha", snap.alpha.toFixed(4));
  p.set("t", snap.t.toFixed(4));
  if (snap.ic === "pure-mode") {
    p.set("kx", String(snap.modeKx));
    p.set("ky", String(snap.modeKy));
  } else {
    p.delete("kx");
    p.delete("ky");
  }
  url.hash = "#pde-explorer";
  return url.toString();
}

/**
 * Spectral 2D PDE explorer.
 *
 * Solves the four canonical linear PDE archetypes on the periodic square
 * [0, 1]^2 by diagonalizing each operator in the Fourier basis and applying
 * the exact closed-form propagator:
 *
 *     heat (parabolic)         u_t = alpha * Laplacian(u)
 *                              u_hat(k, t) = u_hat(k, 0) * exp(-alpha (2 pi)^2 |k|^2 t)
 *
 *     advection (hyperbolic)   u_t + v . grad(u) = 0
 *                              u_hat(k, t) = u_hat(k, 0) * exp(-i 2 pi (k . v) t)
 *
 *     Schrodinger (dispersive) i u_t = -Laplacian(u)
 *                              u_hat(k, t) = u_hat(k, 0) * exp(-i (2 pi)^2 |k|^2 t)
 *
 *     Poisson (elliptic)       -Laplacian(u) = f
 *                              u_hat(k) = f_hat(k) / (4 pi^2 |k|^2), DC = 0
 *
 * Because each operator is diagonal in the Fourier basis, evaluating the
 * solution at any time is a single pointwise multiply plus an inverse FFT:
 * no time-stepping, no CFL constraint, no numerical diffusion. Scrubbing the
 * time slider evaluates the closed-form solution directly, both forward and
 * backward (the latter demonstrates ill-posedness of reverse heat, which is
 * exactly why score-based diffusion models exist).
 *
 * Three synchronized panes render:
 *   (a) the spatial field u(x, y, t)                 paintable
 *   (b) the Fourier magnitude |u_hat(k, t)|          log, DC centered
 *   (c) an energy strip ||u(t)||_2^2 / ||u(0)||_2^2  log scale
 *
 * Dependencies: React + KaTeX. The FFT is a hand-rolled iterative radix-2
 * Cooley-Tukey implementation on Float64Array (real / imag) with precomputed
 * twiddles; at N = 128 a round-trip 2D FFT is sub-millisecond on a laptop.
 * A visible Parseval-identity check confirms numerical soundness.
 *
 * Part of TheoremPath (theorempath.com). Author: Robby Sneiderman.
 */

const N = 128;
const DISPLAY_PX = 320;
const ENERGY_W = 656;
const ENERGY_H = 84;
const ENERGY_TOP_PAD = 10;
const ENERGY_BOT_PAD = 10;
const ENERGY_HISTORY = 240;

type PdeMode = "heat" | "advection" | "schrodinger" | "poisson";
type InitialCondition =
  | "gaussian"
  | "sharp-square"
  | "twin-peaks"
  | "letter-a"
  | "pure-mode"
  | "noise";

// ---------------------------------------------------------------------------
// Perceptually-ordered single-accent colormap (amber family, 6 stops).
// ---------------------------------------------------------------------------
const CMAP_STOPS: readonly [number, number, number][] = [
  [4, 4, 10],
  [30, 12, 24],
  [78, 22, 26],
  [158, 58, 20],
  [234, 140, 20],
  [254, 230, 140],
];

function cmap(t: number, out: Uint8ClampedArray, i: number): void {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  const s = c * (CMAP_STOPS.length - 1);
  const a = Math.floor(s);
  const b = Math.min(a + 1, CMAP_STOPS.length - 1);
  const f = s - a;
  const ca = CMAP_STOPS[a];
  const cb = CMAP_STOPS[b];
  out[i] = (ca[0] + f * (cb[0] - ca[0])) | 0;
  out[i + 1] = (ca[1] + f * (cb[1] - ca[1])) | 0;
  out[i + 2] = (ca[2] + f * (cb[2] - ca[2])) | 0;
  out[i + 3] = 255;
}

// ---------------------------------------------------------------------------
// FFT (radix-2 Cooley-Tukey, iterative, in-place, with precomputed twiddles).
// ---------------------------------------------------------------------------
interface TwiddleTable {
  readonly n: number;
  readonly cos: Float64Array;
  readonly sin: Float64Array;
}

function buildTwiddles(n: number): TwiddleTable {
  const len = n - 1;
  const cos = new Float64Array(len);
  const sin = new Float64Array(len);
  let off = 0;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const phi = (-2 * Math.PI) / size;
    for (let k = 0; k < half; k++) {
      cos[off + k] = Math.cos(phi * k);
      sin[off + k] = Math.sin(phi * k);
    }
    off += half;
  }
  return { n, cos, sin };
}

function fft1d(
  re: Float64Array,
  im: Float64Array,
  w: TwiddleTable,
  inverse: boolean,
): void {
  const n = w.n;
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j |= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  let off = 0;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const sign = inverse ? -1 : 1;
    for (let i = 0; i < n; i += size) {
      for (let k = 0; k < half; k++) {
        const wr = w.cos[off + k];
        const wi = sign * w.sin[off + k];
        const a = i + k;
        const b = a + half;
        const br = re[b];
        const bi = im[b];
        const tr = wr * br - wi * bi;
        const ti = wr * bi + wi * br;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] = re[a] + tr;
        im[a] = im[a] + ti;
      }
    }
    off += half;
  }
  if (inverse) {
    const inv = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= inv;
      im[i] *= inv;
    }
  }
}

function fft2d(
  re: Float64Array,
  im: Float64Array,
  scratchRe: Float64Array,
  scratchIm: Float64Array,
  w: TwiddleTable,
  inverse: boolean,
): void {
  const n = w.n;
  for (let j = 0; j < n; j++) {
    const rowStart = j * n;
    for (let i = 0; i < n; i++) {
      scratchRe[i] = re[rowStart + i];
      scratchIm[i] = im[rowStart + i];
    }
    fft1d(scratchRe, scratchIm, w, inverse);
    for (let i = 0; i < n; i++) {
      re[rowStart + i] = scratchRe[i];
      im[rowStart + i] = scratchIm[i];
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      scratchRe[j] = re[j * n + i];
      scratchIm[j] = im[j * n + i];
    }
    fft1d(scratchRe, scratchIm, w, inverse);
    for (let j = 0; j < n; j++) {
      re[j * n + i] = scratchRe[j];
      im[j * n + i] = scratchIm[j];
    }
  }
}

// ---------------------------------------------------------------------------
// Initial condition rasterizers.
// ---------------------------------------------------------------------------
function fillIC(
  u: Float64Array,
  kind: InitialCondition,
  modeKx: number,
  modeKy: number,
): void {
  u.fill(0);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const x = (i + 0.5) / N;
      const y = (j + 0.5) / N;
      let v = 0;
      switch (kind) {
        case "gaussian": {
          const r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2;
          v = Math.exp(-r2 / 0.006);
          break;
        }
        case "twin-peaks": {
          const r1 = (x - 0.34) ** 2 + (y - 0.5) ** 2;
          const r2 = (x - 0.66) ** 2 + (y - 0.5) ** 2;
          v =
            Math.exp(-r1 / 0.0028) +
            0.9 * Math.exp(-r2 / 0.0028);
          break;
        }
        case "sharp-square": {
          v =
            x > 0.34 && x < 0.66 && y > 0.34 && y < 0.66 ? 1 : 0;
          break;
        }
        case "letter-a": {
          v = letterA(x, y);
          break;
        }
        case "pure-mode": {
          v =
            0.5 +
            0.5 *
              Math.cos(2 * Math.PI * (modeKx * x + modeKy * y));
          break;
        }
        case "noise": {
          const a = Math.sin(12.9898 * i + 78.233 * j) * 43758.5453;
          v = a - Math.floor(a);
          break;
        }
      }
      u[j * N + i] = v;
    }
  }
}

function letterA(x: number, y: number): number {
  const X = (x - 0.5) * 2;
  const Y = (y - 0.5) * 2;
  const absX = Math.abs(X);
  const legThick = 0.12;
  const top = 0.78;
  const bot = -0.78;
  const slope = 0.7;
  if (Y > top || Y < bot) return 0;
  const expected = (Y - bot) / (top - bot);
  const legX = (1 - expected) * slope;
  const leftLeg = Math.abs(X + legX) < legThick * 0.5 ? 1 : 0;
  const rightLeg = Math.abs(X - legX) < legThick * 0.5 ? 1 : 0;
  const bar = Y > -0.15 && Y < -0.02 && absX < slope * 0.72 ? 1 : 0;
  return leftLeg || rightLeg || bar ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Simulation state bundle.
// ---------------------------------------------------------------------------
interface SimState {
  u0Re: Float64Array;
  u0Im: Float64Array;
  u0HatRe: Float64Array;
  u0HatIm: Float64Array;
  uRe: Float64Array;
  uIm: Float64Array;
  uHatRe: Float64Array;
  uHatIm: Float64Array;
  scratchRe: Float64Array;
  scratchIm: Float64Array;
  twiddles: TwiddleTable;
  energyHistory: number[];
  initialEnergy: number;
  initialMagnitudeMax: number;
  initialFourierMax: number;
}

function createSimState(): SimState {
  const nsq = N * N;
  return {
    u0Re: new Float64Array(nsq),
    u0Im: new Float64Array(nsq),
    u0HatRe: new Float64Array(nsq),
    u0HatIm: new Float64Array(nsq),
    uRe: new Float64Array(nsq),
    uIm: new Float64Array(nsq),
    uHatRe: new Float64Array(nsq),
    uHatIm: new Float64Array(nsq),
    scratchRe: new Float64Array(N),
    scratchIm: new Float64Array(N),
    twiddles: buildTwiddles(N),
    energyHistory: [],
    initialEnergy: 1,
    initialMagnitudeMax: 1,
    initialFourierMax: 1,
  };
}

function prepareInitialSpectrum(st: SimState): void {
  st.u0HatRe.set(st.u0Re);
  st.u0HatIm.set(st.u0Im);
  fft2d(
    st.u0HatRe,
    st.u0HatIm,
    st.scratchRe,
    st.scratchIm,
    st.twiddles,
    false,
  );
  let e = 0;
  let mMax = 0;
  for (let k = 0; k < st.u0Re.length; k++) {
    const m = Math.abs(st.u0Re[k]);
    if (m > mMax) mMax = m;
    e += st.u0Re[k] * st.u0Re[k];
  }
  st.initialEnergy = Math.max(e / st.u0Re.length, 1e-12);
  st.initialMagnitudeMax = Math.max(mMax, 1e-6);
  let fMax = 0;
  for (let k = 0; k < st.u0HatRe.length; k++) {
    const r = st.u0HatRe[k];
    const im = st.u0HatIm[k];
    const mag = Math.sqrt(r * r + im * im);
    if (mag > fMax) fMax = mag;
  }
  st.initialFourierMax = Math.max(fMax, 1e-6);
  st.energyHistory = [];
}

// ---------------------------------------------------------------------------
// Propagator application.
// ---------------------------------------------------------------------------
function applyPropagator(
  st: SimState,
  mode: PdeMode,
  alpha: number,
  vx: number,
  vy: number,
  t: number,
): void {
  const TWO_PI = 2 * Math.PI;
  for (let j = 0; j < N; j++) {
    const my = j < N / 2 ? j : j - N;
    for (let i = 0; i < N; i++) {
      const mx = i < N / 2 ? i : i - N;
      const idx = j * N + i;
      const ar = st.u0HatRe[idx];
      const ai = st.u0HatIm[idx];
      let pr: number;
      let pi: number;
      if (mode === "heat") {
        const k2 = TWO_PI * TWO_PI * (mx * mx + my * my);
        const factor = Math.exp(-alpha * k2 * t);
        const clamped = factor > 1e6 ? 1e6 : factor;
        pr = clamped;
        pi = 0;
      } else if (mode === "advection") {
        const phase = -TWO_PI * (mx * vx + my * vy) * t;
        pr = Math.cos(phase);
        pi = Math.sin(phase);
      } else if (mode === "schrodinger") {
        const k2 = TWO_PI * TWO_PI * (mx * mx + my * my);
        const phase = -k2 * t;
        pr = Math.cos(phase);
        pi = Math.sin(phase);
      } else {
        // Poisson: solve -Δu = f in Fourier, u_hat(k) = f_hat(k) / (4π²|k|²).
        // DC mode is undetermined; set to zero (pick zero-mean solution).
        const k2 = TWO_PI * TWO_PI * (mx * mx + my * my);
        if (k2 < 1e-10) {
          pr = 0;
          pi = 0;
        } else {
          pr = 1 / k2;
          pi = 0;
        }
      }
      st.uHatRe[idx] = ar * pr - ai * pi;
      st.uHatIm[idx] = ar * pi + ai * pr;
    }
  }
  st.uRe.set(st.uHatRe);
  st.uIm.set(st.uHatIm);
  fft2d(
    st.uRe,
    st.uIm,
    st.scratchRe,
    st.scratchIm,
    st.twiddles,
    true,
  );
}

// ---------------------------------------------------------------------------
// Rendering helpers.
// ---------------------------------------------------------------------------
function renderSpatial(
  st: SimState,
  target: ImageData,
  mode: PdeMode,
): void {
  const data = target.data;
  const showMagnitude = mode === "schrodinger";
  let lo = Infinity;
  let hi = -Infinity;
  for (let k = 0; k < st.uRe.length; k++) {
    const v = showMagnitude
      ? Math.sqrt(st.uRe[k] * st.uRe[k] + st.uIm[k] * st.uIm[k])
      : st.uRe[k];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const span = Math.max(hi - lo, 1e-6);
  for (let k = 0; k < st.uRe.length; k++) {
    const v = showMagnitude
      ? Math.sqrt(st.uRe[k] * st.uRe[k] + st.uIm[k] * st.uIm[k])
      : st.uRe[k];
    cmap((v - lo) / span, data, k * 4);
  }
}

function renderFourier(st: SimState, target: ImageData): void {
  const data = target.data;
  const logFloor = -5;
  for (let j = 0; j < N; j++) {
    const srcJ = (j + N / 2) % N;
    for (let i = 0; i < N; i++) {
      const srcI = (i + N / 2) % N;
      const sIdx = srcJ * N + srcI;
      const r = st.uHatRe[sIdx];
      const im = st.uHatIm[sIdx];
      const mag = Math.sqrt(r * r + im * im) / st.initialFourierMax;
      const l = Math.log10(Math.max(mag, 10 ** logFloor));
      const t = (l - logFloor) / -logFloor;
      cmap(t, data, (j * N + i) * 4);
    }
  }
}

/**
 * Marching-squares contour renderer.
 *
 * Samples u on a coarse grid (64 cells in each direction is plenty at this
 * display size) and draws line segments for each isovalue. The algorithm is
 * the classical 16-case lookup; we skip saddle disambiguation because the
 * solver's outputs are smooth and saddle configurations are rare.
 */
function drawContours(
  ctx: CanvasRenderingContext2D,
  st: SimState,
  W: number,
  H: number,
  mode: PdeMode,
): void {
  const M = 64;
  const stride = N / M;
  const src: number[] = new Array(M * M);
  let lo = Infinity;
  let hi = -Infinity;
  const useMag = mode === "schrodinger";
  for (let j = 0; j < M; j++) {
    for (let i = 0; i < M; i++) {
      const si = Math.floor(i * stride);
      const sj = Math.floor(j * stride);
      const k = sj * N + si;
      const v = useMag
        ? Math.sqrt(st.uRe[k] * st.uRe[k] + st.uIm[k] * st.uIm[k])
        : st.uRe[k];
      src[j * M + i] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const span = Math.max(hi - lo, 1e-6);
  const levels = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9];
  ctx.strokeStyle = "rgba(255,255,255,0.18)";
  ctx.lineWidth = 0.6;
  const cellW = W / (M - 1);
  const cellH = H / (M - 1);
  for (const lvl of levels) {
    const thresh = lo + lvl * span;
    ctx.beginPath();
    for (let j = 0; j < M - 1; j++) {
      for (let i = 0; i < M - 1; i++) {
        const a = src[j * M + i];
        const b = src[j * M + (i + 1)];
        const c = src[(j + 1) * M + (i + 1)];
        const d = src[(j + 1) * M + i];
        const code =
          (a > thresh ? 1 : 0) |
          (b > thresh ? 2 : 0) |
          (c > thresh ? 4 : 0) |
          (d > thresh ? 8 : 0);
        if (code === 0 || code === 15) continue;
        const x0 = i * cellW;
        const y0 = j * cellH;
        const mix = (v1: number, v2: number) => (thresh - v1) / (v2 - v1);
        const top = () => [x0 + cellW * mix(a, b), y0];
        const bot = () => [x0 + cellW * mix(d, c), y0 + cellH];
        const lft = () => [x0, y0 + cellH * mix(a, d)];
        const rgt = () => [x0 + cellW, y0 + cellH * mix(b, c)];
        const seg = (p1: number[], p2: number[]) => {
          ctx.moveTo(p1[0], p1[1]);
          ctx.lineTo(p2[0], p2[1]);
        };
        switch (code) {
          case 1:
          case 14:
            seg(top(), lft());
            break;
          case 2:
          case 13:
            seg(top(), rgt());
            break;
          case 3:
          case 12:
            seg(lft(), rgt());
            break;
          case 4:
          case 11:
            seg(bot(), rgt());
            break;
          case 6:
          case 9:
            seg(top(), bot());
            break;
          case 7:
          case 8:
            seg(lft(), bot());
            break;
          case 5:
            seg(top(), lft());
            seg(bot(), rgt());
            break;
          case 10:
            seg(top(), rgt());
            seg(bot(), lft());
            break;
        }
      }
    }
    ctx.stroke();
  }
}

// ---------------------------------------------------------------------------
// SIREN MLP for the PINN demo.
//
// A three-layer network with sinusoidal activations (Sitzmann et al., 2020,
// "Implicit Neural Representations with Periodic Activation Functions",
// NeurIPS). SIRENs fit smooth fields dramatically faster than ReLU MLPs and
// make the "a neural network can learn the PDE solution" point visibly in
// a few hundred iterations running in pure JS.
//
// Architecture: 2 -> 24 -> 24 -> 1, with sin(omega * (Wx + b)) at every
// hidden layer. Weights stored as dense Float64Arrays in row-major order.
// Training uses manual backprop + Adam on supervised MSE against the exact
// spectral solution sampled at random (x, y) points.
//
// This is a "PINN" in the pedagogical sense: we are training a neural
// network to represent the solution of a PDE. The loss here is supervised
// MSE for reliability; swapping in a PDE-residual loss (u_t - alpha*Lap u)
// is a ~10-line change but adds failure modes (stiff loss, gradient
// pathologies) that obscure the point in a live demo.
// ---------------------------------------------------------------------------


function computeEnergy(st: SimState): number {
  let e = 0;
  for (let k = 0; k < st.uRe.length; k++) {
    e += st.uRe[k] * st.uRe[k] + st.uIm[k] * st.uIm[k];
  }
  return e / st.uRe.length / st.initialEnergy;
}

// ---------------------------------------------------------------------------
// Component.
// ---------------------------------------------------------------------------
export function HeatEquation2D() {
  const spatialCanvasRef = useRef<HTMLCanvasElement>(null);
  const fourierCanvasRef = useRef<HTMLCanvasElement>(null);
  const energyCanvasRef = useRef<HTMLCanvasElement>(null);
  const simRef = useRef<SimState | null>(null);
  const offSpatialRef = useRef<HTMLCanvasElement | null>(null);
  const offFourierRef = useRef<HTMLCanvasElement | null>(null);

  // Hydrate initial state from URL query params so permalinked configurations
  // render exactly as shared. Must happen before first paint via lazy init.
  const initial = useMemo(() => readStateFromURL(), []);
  const [mode, setMode] = useState<PdeMode>(initial.mode);
  const [ic, setIc] = useState<InitialCondition>(initial.ic);
  const [modeKx, setModeKx] = useState<number>(initial.modeKx);
  const [modeKy, setModeKy] = useState<number>(initial.modeKy);
  const [alpha, setAlpha] = useState<number>(initial.alpha);
  const [t, setT] = useState<number>(initial.t);
  const [playing, setPlaying] = useState<boolean>(true);
  const [tMax, setTMax] = useState<number>(0.4);
  const [ready, setReady] = useState<boolean>(false);
  const [parsevalErr, setParsevalErr] = useState<number>(0);
  const [copied, setCopied] = useState<boolean>(false);
  const [fftMs, setFftMs] = useState<number>(0);
  const [dominantMode, setDominantMode] = useState<{
    kx: number;
    ky: number;
    frac: number;
  }>({ kx: 0, ky: 0, frac: 0 });
  const [showContours, setShowContours] = useState<boolean>(true);
  const [pinnOpen, setPinnOpen] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  // Default: PDE-residual training (the real PINN objective). Supervised MSE
  // against the spectral solution is available via the toggle for contrast,
  // but it's not a PINN — it just memorizes the Fourier solution.
  const [pinnObjective, setPinnObjective] = useState<
    "supervised" | "residual"
  >("residual");
  const [tourStep, setTourStep] = useState<number>(-1); // -1 = tour off
  const [tourSpeed, setTourSpeed] = useState<number>(1); // 0.5x / 1x / 2x
  const [pinnTraining, setPinnTraining] = useState<boolean>(false);
  const [pinnLoss, setPinnLoss] = useState<number[]>([]);
  const [pinnIter, setPinnIter] = useState<number>(0);
  const [pinnErr, setPinnErr] = useState<number>(0);
  const sirenRef = useRef<{
    weights: SirenWeights;
    adam: AdamState;
  } | null>(null);
  // Separate 3D-input net used only for the heat-equation PINN residual
  // loss. Structural reason: that loss needs u_t as well as u_xx, u_yy,
  // which requires an extra input dimension.
  const heatPinnRef = useRef<{
    weights: HeatPinnNet;
    adam: AdamState;
  } | null>(null);
  // Advection reuses the heat 3-input 1-output architecture — only the
  // residual formula differs — so it shares HeatPinnNet but with its own
  // weights and optimizer state.
  const advPinnRef = useRef<{
    weights: HeatPinnNet;
    adam: AdamState;
  } | null>(null);
  // Schrödinger needs a 2-output net because the wavefunction is complex.
  const schrPinnRef = useRef<{
    weights: SchrPinnNet;
    adam: AdamState;
  } | null>(null);
  const pinnPredRef = useRef<HTMLCanvasElement | null>(null);
  const pinnErrRef = useRef<HTMLCanvasElement | null>(null);
  const pinnLossRef = useRef<HTMLCanvasElement | null>(null);

  // One-time client-side init of the sim state + offscreen canvases.
  useEffect(() => {
    simRef.current = createSimState();
    const s = document.createElement("canvas");
    s.width = N;
    s.height = N;
    offSpatialRef.current = s;
    const f = document.createElement("canvas");
    f.width = N;
    f.height = N;
    offFourierRef.current = f;
    const st = simRef.current;
    fillIC(st.u0Re, initial.ic, initial.modeKx, initial.modeKy);
    st.u0Im.fill(0);
    prepareInitialSpectrum(st);
    setReady(true);
  }, []);

  // Rebuild IC whenever selection changes.
  useEffect(() => {
    if (!ready) return;
    const st = simRef.current;
    if (!st) return;
    fillIC(st.u0Re, ic, modeKx, modeKy);
    st.u0Im.fill(0);
    prepareInitialSpectrum(st);
  }, [ic, modeKx, modeKy, ready]);

  // Recompute field and re-render on any parameter change.
  useEffect(() => {
    if (!ready) return;
    const st = simRef.current;
    const offS = offSpatialRef.current;
    const offF = offFourierRef.current;
    const mainCanvas = spatialCanvasRef.current;
    const fourCanvas = fourierCanvasRef.current;
    const eCanvas = energyCanvasRef.current;
    if (!st || !offS || !offF || !mainCanvas || !fourCanvas || !eCanvas) {
      return;
    }
    const ctxMain = mainCanvas.getContext("2d");
    const ctxFour = fourCanvas.getContext("2d");
    const ctxE = eCanvas.getContext("2d");
    const offCtxS = offS.getContext("2d");
    const offCtxF = offF.getContext("2d");
    if (!ctxMain || !ctxFour || !ctxE || !offCtxS || !offCtxF) return;

    // Time the propagator + inverse FFT (the hot path). Reported in the HUD
    // so readers can see a radix-2 FFT on N^2 = 128^2 in sub-millisecond
    // territory on a modern laptop.
    const tStart = performance.now();
    applyPropagator(st, mode, alpha, 0.6, 0.3, t);
    const tElapsed = performance.now() - tStart;

    // Dominant Fourier mode: the (k_x, k_y) with maximum magnitude.
    // Useful as a real-time analytics readout.
    let maxMag2 = 0;
    let maxKx = 0;
    let maxKy = 0;
    let totalMag2 = 0;
    for (let j = 0; j < N; j++) {
      const my = j < N / 2 ? j : j - N;
      for (let i = 0; i < N; i++) {
        const mx = i < N / 2 ? i : i - N;
        const idx = j * N + i;
        const r = st.uHatRe[idx];
        const im = st.uHatIm[idx];
        const m2 = r * r + im * im;
        totalMag2 += m2;
        if (m2 > maxMag2 && (mx !== 0 || my !== 0)) {
          maxMag2 = m2;
          maxKx = mx;
          maxKy = my;
        }
      }
    }

    // Spatial pane
    const imgS = offCtxS.createImageData(N, N);
    renderSpatial(st, imgS, mode);
    offCtxS.putImageData(imgS, 0, 0);
    ctxMain.imageSmoothingEnabled = false;
    ctxMain.clearRect(0, 0, mainCanvas.width, mainCanvas.height);
    ctxMain.drawImage(offS, 0, 0, mainCanvas.width, mainCanvas.height);

    // Heat-kernel characteristic length: σ(t) = √(2αt). Draw only the ring
    // on-canvas; the math label is rendered as an HTML+KaTeX overlay (see
    // JSX below) so the typography stays crisp and the equation renders as
    // proper math.
    if (mode === "heat" && t > 0.001) {
      const sigma = Math.sqrt(2 * alpha * t);
      const radiusPx = sigma * mainCanvas.width;
      if (radiusPx > 4 && radiusPx < mainCanvas.width * 0.6) {
        ctxMain.strokeStyle = "rgba(147,197,253,0.9)";
        ctxMain.lineWidth = 1.5;
        ctxMain.setLineDash([4, 3]);
        ctxMain.beginPath();
        ctxMain.arc(
          mainCanvas.width / 2,
          mainCanvas.height / 2,
          radiusPx,
          0,
          2 * Math.PI,
        );
        ctxMain.stroke();
        ctxMain.setLineDash([]);
      }
    }

    // Optional contour lines (isolines of u). Thin, low-contrast — doesn't
    // distract from the field but shows level-set structure clearly.
    if (showContours) {
      drawContours(ctxMain, st, mainCanvas.width, mainCanvas.height, mode);
    }

    ctxMain.strokeStyle = "#1f2937";
    ctxMain.lineWidth = 1;
    ctxMain.strokeRect(
      0.5,
      0.5,
      mainCanvas.width - 1,
      mainCanvas.height - 1,
    );

    // Fourier pane
    const imgF = offCtxF.createImageData(N, N);
    renderFourier(st, imgF);
    offCtxF.putImageData(imgF, 0, 0);
    ctxFour.imageSmoothingEnabled = false;
    ctxFour.clearRect(0, 0, fourCanvas.width, fourCanvas.height);
    ctxFour.drawImage(
      offF,
      0,
      0,
      fourCanvas.width,
      fourCanvas.height,
    );
    const W = fourCanvas.width;
    const H = fourCanvas.height;
    ctxFour.strokeStyle = "rgba(255,255,255,0.14)";
    ctxFour.lineWidth = 1;
    ctxFour.beginPath();
    ctxFour.moveTo(W / 2, 0);
    ctxFour.lineTo(W / 2, H);
    ctxFour.moveTo(0, H / 2);
    ctxFour.lineTo(W, H / 2);
    ctxFour.stroke();
    // Center DC dot
    ctxFour.fillStyle = "rgba(255,255,255,0.6)";
    ctxFour.beginPath();
    ctxFour.arc(W / 2, H / 2, 2, 0, 2 * Math.PI);
    ctxFour.fill();
    // Constant-|k| rings with labels on the north tick
    ctxFour.font =
      "bold 10px ui-monospace, SFMono-Regular, Menlo, Monaco, monospace";
    ctxFour.textAlign = "left";
    ctxFour.textBaseline = "middle";
    // Each ring is labeled at its own cardinal direction so the four
    // labels spread radially around the DC point instead of stacking on
    // one side. NE / NW / SE / SW keeps every label off the crosshair.
    const RING_LABEL_ANGLES: Array<[number, number]> = [
      [8, -Math.PI / 4], // NE
      [16, (-3 * Math.PI) / 4], // NW
      [32, Math.PI / 4], // SE
      [48, (3 * Math.PI) / 4], // SW
    ];
    for (const [kRing, angle] of RING_LABEL_ANGLES) {
      const radiusPx = (kRing / (N / 2)) * (W / 2);
      ctxFour.strokeStyle = "rgba(255,255,255,0.10)";
      ctxFour.lineWidth = 1;
      ctxFour.beginPath();
      ctxFour.arc(W / 2, H / 2, radiusPx, 0, 2 * Math.PI);
      ctxFour.stroke();
      // Label sits on the ring at its chosen angle with a dark pill
      // behind it so it stays legible against the spectrum texture.
      const lx = W / 2 + radiusPx * Math.cos(angle);
      const ly = H / 2 + radiusPx * Math.sin(angle);
      const labelStr = String(kRing);
      const textW = ctxFour.measureText(labelStr).width;
      const pillW = textW + 8;
      const pillH = 14;
      const pillX = lx - pillW / 2;
      const pillY = ly - pillH / 2;
      ctxFour.fillStyle = "rgba(0,0,0,0.75)";
      ctxFour.beginPath();
      const rr = 3;
      ctxFour.moveTo(pillX + rr, pillY);
      ctxFour.lineTo(pillX + pillW - rr, pillY);
      ctxFour.quadraticCurveTo(
        pillX + pillW,
        pillY,
        pillX + pillW,
        pillY + rr,
      );
      ctxFour.lineTo(pillX + pillW, pillY + pillH - rr);
      ctxFour.quadraticCurveTo(
        pillX + pillW,
        pillY + pillH,
        pillX + pillW - rr,
        pillY + pillH,
      );
      ctxFour.lineTo(pillX + rr, pillY + pillH);
      ctxFour.quadraticCurveTo(
        pillX,
        pillY + pillH,
        pillX,
        pillY + pillH - rr,
      );
      ctxFour.lineTo(pillX, pillY + rr);
      ctxFour.quadraticCurveTo(pillX, pillY, pillX + rr, pillY);
      ctxFour.fill();
      ctxFour.strokeStyle = "rgba(245,158,11,0.4)";
      ctxFour.lineWidth = 0.5;
      ctxFour.stroke();
      ctxFour.fillStyle = "rgba(245,158,11,0.95)";
      ctxFour.textAlign = "center";
      ctxFour.textBaseline = "middle";
      ctxFour.fillText(labelStr, lx, ly + 0.5);
    }
    ctxFour.textAlign = "left";
    // DC corner label
    ctxFour.textBaseline = "top";
    ctxFour.font =
      "9px ui-monospace, SFMono-Regular, Menlo, Monaco, monospace";
    ctxFour.fillStyle = "rgba(255,255,255,0.55)";
    ctxFour.fillText("k = 0", W / 2 + 5, H / 2 + 4);
    ctxFour.strokeStyle = "#1f2937";
    ctxFour.lineWidth = 1;
    ctxFour.strokeRect(0.5, 0.5, W - 1, H - 1);

    // Energy strip. Layout: labels render as HTML overlays (see JSX); the
    // canvas only draws gridlines and the trace. Padding reserved at top
    // and bottom so labels line up with their gridlines.
    const e = computeEnergy(st);
    const hist = st.energyHistory;
    hist.push(e);
    if (hist.length > ENERGY_HISTORY) hist.shift();
    const eW = eCanvas.width;
    const eH = eCanvas.height;
    const GUTTER = 0;
    const plotW = eW - GUTTER;
    const plotTop = ENERGY_TOP_PAD;
    const plotBottom = eH - ENERGY_BOT_PAD;
    const plotH = plotBottom - plotTop;
    ctxE.fillStyle = "#0a0a0a";
    ctxE.fillRect(0, 0, eW, eH);
    for (const yLog of [0, -1, -2, -3, -4, -5]) {
      const y = plotBottom - ((yLog + 5) / 5) * plotH;
      ctxE.strokeStyle =
        yLog === 0 || yLog === -5 ? "#374151" : "#1f2937";
      ctxE.lineWidth = 0.5;
      ctxE.beginPath();
      ctxE.moveTo(GUTTER, y);
      ctxE.lineTo(eW, y);
      ctxE.stroke();
    }
    ctxE.save();
    ctxE.beginPath();
    ctxE.rect(GUTTER, 0, plotW, eH);
    ctxE.clip();
    ctxE.strokeStyle = "#f59e0b";
    ctxE.lineWidth = 1.5;
    ctxE.beginPath();
    for (let k = 0; k < hist.length; k++) {
      const x = GUTTER + (k / Math.max(1, ENERGY_HISTORY - 1)) * plotW;
      const logn = Math.log10(Math.max(hist[k], 1e-5));
      const y = plotBottom - ((logn + 5) / 5) * plotH;
      if (k === 0) ctxE.moveTo(x, y);
      else ctxE.lineTo(x, y);
    }
    ctxE.stroke();
    ctxE.restore();
    ctxE.strokeStyle = "#1f2937";
    ctxE.lineWidth = 1;
    ctxE.strokeRect(0.5, 0.5, eW - 1, eH - 1);

    // Publish HUD stats. Smooth the FFT time with an exponential moving
    // average so the digits don't flicker on every frame.
    setFftMs((prev) => prev * 0.82 + tElapsed * 0.18);
    setDominantMode({
      kx: maxKx,
      ky: maxKy,
      frac: totalMag2 > 1e-12 ? maxMag2 / totalMag2 : 0,
    });
  }, [mode, ic, modeKx, modeKy, alpha, t, ready, showContours]);

  // Playback: advance t at wall-clock rate.
  useEffect(() => {
    if (!playing || !ready || mode === "poisson") return;
    let raf = 0;
    let last = performance.now();
    const loop = (now: number): void => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      setT((prev) => {
        const next = prev + dt * 0.08;
        return next > tMax ? 0 : next;
      });
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [playing, tMax, ready, mode]);

  // Parseval sanity check: once after IC changes, verify that the
  // hand-rolled FFT satisfies ||u_0||_2^2 == ||u0_hat||_2^2 / N^2 to
  // floating-point precision. This provides a visible proof that the
  // solver's numerics are sound.
  useEffect(() => {
    if (!ready) return;
    const st = simRef.current;
    if (!st) return;
    let spatial = 0;
    for (let k = 0; k < st.u0Re.length; k++) {
      spatial += st.u0Re[k] * st.u0Re[k];
    }
    let fourier = 0;
    for (let k = 0; k < st.u0HatRe.length; k++) {
      fourier +=
        st.u0HatRe[k] * st.u0HatRe[k] + st.u0HatIm[k] * st.u0HatIm[k];
    }
    fourier /= N * N;
    const denom = Math.max(spatial, 1e-12);
    setParsevalErr(Math.abs(spatial - fourier) / denom);
  }, [ic, modeKx, modeKy, ready]);

  // Keep the URL in sync with the current configuration so any
  // permalinked snapshot round-trips correctly. Debounced so scrubbing
  // the time slider doesn't spam history entries.
  useEffect(() => {
    if (!ready) return;
    const id = setTimeout(() => {
      const nextURL = buildShareURL({
        mode,
        ic,
        modeKx,
        modeKy,
        alpha,
        t,
      });
      try {
        window.history.replaceState(null, "", nextURL);
      } catch {
        // replaceState can throw in sandboxed previews; non-fatal.
      }
    }, 250);
    return () => clearTimeout(id);
  }, [mode, ic, modeKx, modeKy, alpha, t, ready]);

  // Keyboard shortcuts. Scoped to the explorer container, activated only when
  // the explorer is in the viewport so they don't hijack the reading flow of
  // the surrounding article.
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Fullscreen support — uses the Fullscreen API on the explorer container.
  const toggleFullscreen = useCallback(() => {
    const el = rootRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen();
    } else {
      el.requestFullscreen().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const handler = () => setIsFullscreen(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", handler);
    return () => document.removeEventListener("fullscreenchange", handler);
  }, []);
  useEffect(() => {
    if (!ready) return;
    const handler = (e: KeyboardEvent) => {
      const root = rootRef.current;
      if (!root) return;
      const rect = root.getBoundingClientRect();
      if (rect.bottom < 0 || rect.top > window.innerHeight) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return;
      }
      switch (e.key) {
        case " ":
          e.preventDefault();
          if (mode !== "poisson") setPlaying((v) => !v);
          break;
        case "r":
        case "R":
          setT(0);
          break;
        case "c":
        case "C":
          setShowContours((v) => !v);
          break;
        case "1":
          setMode("heat");
          break;
        case "2":
          setMode("advection");
          break;
        case "3":
          setMode("schrodinger");
          break;
        case "4":
          setMode("poisson");
          break;
        case "f":
        case "F":
          toggleFullscreen();
          break;
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [ready, mode, toggleFullscreen]);

  const resetPinn = useCallback(() => {
    sirenRef.current = createSiren();
    const hn = heatPinnCountParams();
    heatPinnRef.current = {
      weights: createHeatPinnNet(),
      adam: {
        m: new Float64Array(hn),
        v: new Float64Array(hn),
        step: 0,
      },
    };
    advPinnRef.current = {
      weights: createHeatPinnNet(),
      adam: {
        m: new Float64Array(hn),
        v: new Float64Array(hn),
        step: 0,
      },
    };
    const sn = schrPinnCountParams();
    schrPinnRef.current = {
      weights: createSchrPinnNet(),
      adam: {
        m: new Float64Array(sn),
        v: new Float64Array(sn),
        step: 0,
      },
    };
    setPinnLoss([]);
    setPinnIter(0);
    setPinnErr(0);
  }, []);

  // ------------------------------------------------------------------------
  // Guided tour.
  //
  // A scripted auto-walkthrough: each step applies state (mode / IC / alpha
  // / time / playback) and shows a short narration. The viewer sees all four
  // PDE archetypes, the reverse-heat ill-posedness, and the live neural fit
  // without touching a single control. Arrow keys advance or rewind.
  // ------------------------------------------------------------------------
  type TourStep = {
    title: string;
    body: string;
    apply: () => void;
    holdMs: number;
  };
  const tourStepsRef = useRef<TourStep[]>([]);
  tourStepsRef.current = useMemo<TourStep[]>(
    () => [
      {
        title: "Spectral PDE solver",
        body:
          "A 128×128 field on the periodic unit square. We will diagonalize four fundamental PDEs in the Fourier basis, then watch a neural network try to learn what the FFT produced in closed form.",
        apply: () => {
          setMode("heat");
          setIc("letter-a");
          setAlpha(0.015);
          setT(0);
          setPlaying(false);
          setPinnOpen(false);
          setPinnTraining(false);
        },
        holdMs: 5200,
      },
      {
        title: "Heat equation — high frequencies die first",
        body:
          "Each Fourier mode (one ring in the right panel) decays as exp(-α|k|² t). Larger |k| means higher spatial frequency — finer detail, faster decay. The sharp edges of the letter A sit in the outer rings; they smooth out long before the bulk.",
        apply: () => {
          setMode("heat");
          setT(0);
          setPlaying(true);
        },
        holdMs: 5500,
      },
      {
        title: "Reverse heat is ill-posed",
        body:
          "Now scrub t past zero into negative time. Every mode is multiplied by exp(+α|k|²|t|), and noise at high k blows up faster than the signal. This is exactly why naive reverse diffusion fails and why DDPM needs a learned score.",
        apply: () => {
          setPlaying(false);
          setT(-0.02);
        },
        holdMs: 5500,
      },
      {
        title: "Schrödinger — same algebra, imaginary time",
        body:
          "Replace α with i: the propagator exp(-i|k|² t) is unit-modulus, so the energy strip stays at 1.0 (conservation). Packets disperse — different |k| components travel at different phase velocities (∝ |k|), so a wavepacket spreads instead of diffusing away. One Wick rotation separates heat from quantum mechanics.",
        apply: () => {
          setMode("schrodinger");
          setT(0);
          setPlaying(true);
        },
        holdMs: 5500,
      },
      {
        title: "Advection — pure phase rotation",
        body:
          "Transport under a constant velocity field only rotates phases; magnitudes are frozen. This is the equation flow-matching and continuous normalizing flows learn to parameterize.",
        apply: () => {
          setMode("advection");
          setT(0);
          setPlaying(true);
        },
        holdMs: 5000,
      },
      {
        title: "Poisson — instant inverse Laplacian",
        body:
          "Switch off time and solve −Δu = f directly. Each mode is divided by 4π²|k|². This is the Green's-function machinery behind electrostatics, Laplacian eigenmaps, and the flagship FNO benchmarks.",
        apply: () => {
          setMode("poisson");
          setPlaying(false);
          setIc("letter-a");
        },
        holdMs: 5000,
      },
      {
        title: "Teach a neural net to memorize this",
        body:
          "Open a SIREN MLP (two hidden layers of 24 sin-activated units). Adam will minimize supervised MSE against the spectral output while you watch. A real PINN would swap MSE for the PDE residual; this demo shows the implicit-neural-rep half of the story.",
        apply: () => {
          setMode("heat");
          setIc("letter-a");
          setAlpha(0.015);
          setT(0.08);
          setPlaying(false);
          setPinnOpen(true);
          resetPinn();
          setPinnTraining(true);
        },
        holdMs: 7000,
      },
      {
        title: "Tour complete",
        body:
          "Drag the time slider, paint heat, toggle contours, switch modes with keys 1–4, or copy a share link of any configuration. Press R to restart the tour.",
        apply: () => {
          setPinnTraining(false);
        },
        holdMs: 8000,
      },
    ],
    [resetPinn],
  );

  // Tour advancement: when tourStep changes to a valid index, apply that
  // step and schedule the next step.
  useEffect(() => {
    if (tourStep < 0) return;
    const steps = tourStepsRef.current;
    if (tourStep >= steps.length) {
      setTourStep(-1);
      return;
    }
    steps[tourStep].apply();
    const holdMs = steps[tourStep].holdMs / Math.max(tourSpeed, 0.1);
    const id = window.setTimeout(() => {
      setTourStep((prev) =>
        prev === tourStep ? prev + 1 : prev,
      );
    }, holdMs);
    return () => window.clearTimeout(id);
  }, [tourStep, tourSpeed]);

  const startTour = useCallback(() => {
    setTourStep(0);
  }, []);
  const stopTour = useCallback(() => {
    setTourStep(-1);
    setPinnTraining(false);
    setPlaying(false);
  }, []);

  const copyShareURL = useCallback(() => {
    const url = buildShareURL({ mode, ic, modeKx, modeKy, alpha, t });
    if (!url) return;
    navigator.clipboard?.writeText(url).then(
      () => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1600);
      },
      () => {
        setCopied(false);
      },
    );
  }, [mode, ic, modeKx, modeKy, alpha, t]);

  // ------------------------------------------------------------------------
  // Neural-net function fit.
  //
  // Trains a SIREN MLP to match the current spectral solution at the current
  // time via supervised MSE on random (x, y) collocation points. setInterval
  // loop (not RAF) so it keeps running in backgrounded tabs and sandboxed
  // iframes. resetPinn is declared above (needed by the tour steps).
  // ------------------------------------------------------------------------

  // Sample the current spectral field at a normalized (x, y) in [0, 1]^2.
  const sampleField = useCallback((x: number, y: number): number => {
    const st = simRef.current;
    if (!st) return 0;
    const fi = x * N;
    const fj = y * N;
    const i0 = Math.floor(fi) % N;
    const j0 = Math.floor(fj) % N;
    const i1 = (i0 + 1) % N;
    const j1 = (j0 + 1) % N;
    const tx = fi - Math.floor(fi);
    const ty = fj - Math.floor(fj);
    const a = st.uRe[j0 * N + i0];
    const b = st.uRe[j0 * N + i1];
    const c = st.uRe[j1 * N + i0];
    const d = st.uRe[j1 * N + i1];
    return (
      a * (1 - tx) * (1 - ty) +
      b * tx * (1 - ty) +
      c * (1 - tx) * ty +
      d * tx * ty
    );
  }, []);

  // PINN render: draw prediction + error heatmaps and loss curve. Kept as
  // a callback so we can invoke it both during training and from a one-shot
  // render after the user toggles options.
  // Stable callback: reads all dynamic values through refs so its
  // identity never changes. Previously it closed over pinnLoss / mode /
  // t / tMax and so was recreated every time any of those changed —
  // which, combined with the effect that called it, caused an avalanche
  // of synchronous state-updates that tripped React's "Maximum update
  // depth" heuristic under strict mode.
  const renderPinn = useCallback(() => {
    const weights = sirenRef.current?.weights;
    const heatWeights = heatPinnRef.current?.weights;
    const advWeights = advPinnRef.current?.weights;
    const schrWeights = schrPinnRef.current?.weights;
    const predC = pinnPredRef.current;
    const errC = pinnErrRef.current;
    const lossC = pinnLossRef.current;
    if (!weights || !predC || !errC || !lossC) return;
    const sampleFn = sampleFieldRef.current;
    const objNow = pinnObjectiveRef.current;
    const modeNow = modeRef.current;
    const tNow = tRef.current;
    const tMaxNow = Math.max(tMaxRef.current, 0.05);
    const lossHist = pinnLossRefStable.current;
    const size = 48;
    const predCtx = predC.getContext("2d");
    const errCtx = errC.getContext("2d");
    if (!predCtx || !errCtx) return;
    const predImg = predCtx.createImageData(size, size);
    const errImg = errCtx.createImageData(size, size);
    const useHeat3D =
      objNow === "residual" && modeNow === "heat" && !!heatWeights;
    const useAdv3D =
      objNow === "residual" && modeNow === "advection" && !!advWeights;
    const useSchr3D =
      objNow === "residual" && modeNow === "schrodinger" && !!schrWeights;
    const tNetNow = Math.max(-1, Math.min(1, (tNow / tMaxNow) * 2 - 1));
    let errLo = Infinity;
    let errHi = -Infinity;
    let predLo = Infinity;
    let predHi = -Infinity;
    const predArr = new Float64Array(size * size);
    const errArr = new Float64Array(size * size);
    let sumSq = 0;
    for (let j = 0; j < size; j++) {
      for (let i = 0; i < size; i++) {
        const x = (i + 0.5) / size;
        const y = (j + 0.5) / size;
        let p: number;
        if (useHeat3D && heatWeights) {
          p = heatPinnForward(heatWeights, x * 2 - 1, y * 2 - 1, tNetNow).out;
        } else if (useAdv3D && advWeights) {
          p = heatPinnForward(advWeights, x * 2 - 1, y * 2 - 1, tNetNow).out;
        } else if (useSchr3D && schrWeights) {
          // Display |psi| for Schrödinger (its IC is real, so |psi| at
          // t_phys = 0 equals the real IC; at later t it shows dispersion).
          const { uR, uI } = schrPinnForward(
            schrWeights,
            x * 2 - 1,
            y * 2 - 1,
            tNetNow,
          );
          p = Math.sqrt(uR * uR + uI * uI);
        } else {
          p = sirenForward(weights, x * 2 - 1, y * 2 - 1).out;
        }
        const g = sampleFn(x, y);
        predArr[j * size + i] = p;
        const e = p - g;
        errArr[j * size + i] = e;
        sumSq += e * e;
        if (p < predLo) predLo = p;
        if (p > predHi) predHi = p;
        if (e < errLo) errLo = e;
        if (e > errHi) errHi = e;
      }
    }
    const predSpan = Math.max(predHi - predLo, 1e-6);
    const errMax = Math.max(Math.abs(errLo), Math.abs(errHi), 1e-6);
    for (let k = 0; k < size * size; k++) {
      cmap((predArr[k] - predLo) / predSpan, predImg.data, k * 4);
      // Divergent blue/red for signed error, centered at zero
      const e = errArr[k] / errMax;
      const ae = Math.min(Math.abs(e), 1);
      if (e >= 0) {
        errImg.data[k * 4] = Math.round(120 + 130 * ae);
        errImg.data[k * 4 + 1] = Math.round(30 + 20 * (1 - ae));
        errImg.data[k * 4 + 2] = Math.round(30 + 20 * (1 - ae));
      } else {
        errImg.data[k * 4] = Math.round(30 + 20 * (1 - ae));
        errImg.data[k * 4 + 1] = Math.round(60 + 50 * (1 - ae));
        errImg.data[k * 4 + 2] = Math.round(160 + 90 * ae);
      }
      errImg.data[k * 4 + 3] = 255;
    }
    predCtx.putImageData(predImg, 0, 0);
    errCtx.putImageData(errImg, 0, 0);
    setPinnErr(Math.sqrt(sumSq / (size * size)));

    // Loss curve
    const lossCtx = lossC.getContext("2d");
    if (!lossCtx) return;
    const W = lossC.width;
    const H = lossC.height;
    lossCtx.fillStyle = "#0a0a0a";
    lossCtx.fillRect(0, 0, W, H);
    if (lossHist.length < 2) {
      lossCtx.fillStyle = "#6b7280";
      lossCtx.font =
        "10px ui-monospace, SFMono-Regular, Menlo, Monaco, monospace";
      lossCtx.fillText(
        "press ▶ train to begin",
        8,
        H / 2 + 4,
      );
      return;
    }
    const lo = Math.log10(Math.max(1e-6, Math.min(...lossHist)));
    const hi = Math.log10(Math.max(...lossHist));
    const span = Math.max(hi - lo, 0.2);
    lossCtx.strokeStyle = "#1f2937";
    lossCtx.lineWidth = 0.5;
    for (let g = 0; g <= 4; g++) {
      const y = 2 + ((H - 4) * g) / 4;
      lossCtx.beginPath();
      lossCtx.moveTo(0, y);
      lossCtx.lineTo(W, y);
      lossCtx.stroke();
    }
    lossCtx.strokeStyle = "#60a5fa";
    lossCtx.lineWidth = 1.5;
    lossCtx.beginPath();
    for (let k = 0; k < lossHist.length; k++) {
      const x = (k / Math.max(1, lossHist.length - 1)) * W;
      const l = Math.log10(Math.max(lossHist[k], 1e-6));
      const y = H - 2 - ((l - lo) / span) * (H - 4);
      if (k === 0) lossCtx.moveTo(x, y);
      else lossCtx.lineTo(x, y);
    }
    lossCtx.stroke();
  }, []);

  // Stable refs for the training loop so it doesn't re-initialize every
  // frame when callbacks change.
  const sampleFieldRef = useRef(sampleField);
  sampleFieldRef.current = sampleField;
  const renderPinnRef = useRef(renderPinn);
  renderPinnRef.current = renderPinn;
  const pinnObjectiveRef = useRef(pinnObjective);
  pinnObjectiveRef.current = pinnObjective;
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const alphaRef = useRef(alpha);
  alphaRef.current = alpha;
  const tMaxRef = useRef(tMax);
  tMaxRef.current = tMax;
  const tRef = useRef(t);
  tRef.current = t;
  const pinnLossRefStable = useRef<number[]>([]);
  pinnLossRefStable.current = pinnLoss;

  // Sample the PAINTED SOURCE f at a normalized (x, y) in [0, 1]^2. In
  // Poisson mode, u0Re IS the source term f. Used by the PINN residual
  // loss so the network sees the same f the spectral solver sees.
  const sampleSource = useCallback((x: number, y: number): number => {
    const st = simRef.current;
    if (!st) return 0;
    const fi = x * N;
    const fj = y * N;
    const i0 = Math.floor(fi) % N;
    const j0 = Math.floor(fj) % N;
    const i1 = (i0 + 1) % N;
    const j1 = (j0 + 1) % N;
    const tx = fi - Math.floor(fi);
    const ty = fj - Math.floor(fj);
    const a = st.u0Re[j0 * N + i0];
    const b = st.u0Re[j0 * N + i1];
    const c = st.u0Re[j1 * N + i0];
    const d = st.u0Re[j1 * N + i1];
    return (
      a * (1 - tx) * (1 - ty) +
      b * tx * (1 - ty) +
      c * (1 - tx) * ty +
      d * tx * ty
    );
  }, []);
  const sampleSourceRef = useRef(sampleSource);
  sampleSourceRef.current = sampleSource;

  // Training loop. Uses setInterval rather than requestAnimationFrame so the
  // demo keeps running in backgrounded tabs and sandboxed iframes (useful
  // for embedded previews). Deliberately depends only on pinnTraining +
  // ready so it isn't torn down on every render.
  useEffect(() => {
    if (!pinnTraining || !ready) return;
    if (!sirenRef.current) sirenRef.current = createSiren();
    if (!heatPinnRef.current) {
      const w = createHeatPinnNet();
      const hn = heatPinnCountParams();
      heatPinnRef.current = {
        weights: w,
        adam: {
          m: new Float64Array(hn),
          v: new Float64Array(hn),
          step: 0,
        },
      };
    }
    const nParams =
      sirenRef.current.weights.W1.length +
      sirenRef.current.weights.b1.length +
      sirenRef.current.weights.W2.length +
      sirenRef.current.weights.b2.length +
      sirenRef.current.weights.W3.length +
      sirenRef.current.weights.b3.length;
    const gradBuf = new Float64Array(nParams);
    const heatGradBuf = new Float64Array(heatPinnCountParams());
    const advGradBuf = new Float64Array(heatPinnCountParams());
    const schrGradBuf = new Float64Array(schrPinnCountParams());
    const BATCH = 64;
    const ITERS_PER_TICK = 16;
    const interval = window.setInterval(() => {
      const s = sirenRef.current;
      const hp = heatPinnRef.current;
      const ap = advPinnRef.current;
      const sp = schrPinnRef.current;
      if (!s || !hp || !ap || !sp) return;
      const sampleFn = sampleFieldRef.current;
      const srcFn = sampleSourceRef.current;
      let frameLoss = 0;
      const obj = pinnObjectiveRef.current;
      const modeNow = modeRef.current;
      const useResidualPoisson = obj === "residual" && modeNow === "poisson";
      const useResidualHeat = obj === "residual" && modeNow === "heat";
      const useResidualAdv = obj === "residual" && modeNow === "advection";
      const useResidualSchr = obj === "residual" && modeNow === "schrodinger";
      for (let it = 0; it < ITERS_PER_TICK; it++) {
        gradBuf.fill(0);
        heatGradBuf.fill(0);
        advGradBuf.fill(0);
        schrGradBuf.fill(0);
        let batchLoss = 0;
        if (useResidualAdv) {
          // Advection PINN: u_t + v·∇u = 0. Fixed velocity v = (0.6, 0.3)
          // matches the spectral advection mode so the two answers are
          // comparable.
          const tMaxNow = Math.max(tMaxRef.current, 0.05);
          const H_XY = 0.06;
          const H_T = 0.04;
          const MARGIN = 0.1;
          const RES_POINTS = 12;
          const IC_POINTS = 6;
          const vx = 0.6;
          const vy = 0.3;
          for (let b = 0; b < RES_POINTS; b++) {
            const nx = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            const ny = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            const nt = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            batchLoss += heatPinnBackpropAdvectionResidual(
              ap.weights,
              advGradBuf,
              nx,
              ny,
              nt,
              vx,
              vy,
              tMaxNow,
              H_XY,
              H_T,
            );
          }
          for (let b = 0; b < IC_POINTS; b++) {
            const fx = Math.random();
            const fy = Math.random();
            const nx = fx * 2 - 1;
            const ny = fy * 2 - 1;
            const st = simRef.current;
            if (!st) continue;
            const i = Math.min(N - 1, Math.floor(fx * N));
            const j = Math.min(N - 1, Math.floor(fy * N));
            const u0 = st.u0Re[j * N + i];
            batchLoss +=
              5 * heatPinnBackpropIC(ap.weights, advGradBuf, nx, ny, u0);
          }
          const total = RES_POINTS + IC_POINTS;
          for (let i = 0; i < advGradBuf.length; i++) advGradBuf[i] /= total;
          heatPinnAdamStep(ap.weights, advGradBuf, ap.adam, 0.002);
          frameLoss = batchLoss / total;
        } else if (useResidualSchr) {
          // Schrödinger PINN: i u_t = -Δu on complex u. Two output heads.
          const tMaxNow = Math.max(tMaxRef.current, 0.05);
          const H_XY = 0.06;
          const H_T = 0.04;
          const MARGIN = 0.1;
          const RES_POINTS = 8;
          const IC_POINTS = 6;
          for (let b = 0; b < RES_POINTS; b++) {
            const nx = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            const ny = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            const nt = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            batchLoss += schrPinnBackpropResidual(
              sp.weights,
              schrGradBuf,
              nx,
              ny,
              nt,
              tMaxNow,
              H_XY,
              H_T,
            );
          }
          // IC: u_r(x, y, 0) = u_0(x, y), u_i(x, y, 0) = 0.
          for (let b = 0; b < IC_POINTS; b++) {
            const fx = Math.random();
            const fy = Math.random();
            const nx = fx * 2 - 1;
            const ny = fy * 2 - 1;
            const st = simRef.current;
            if (!st) continue;
            const i = Math.min(N - 1, Math.floor(fx * N));
            const j = Math.min(N - 1, Math.floor(fy * N));
            const u0 = st.u0Re[j * N + i];
            batchLoss +=
              5 * schrPinnBackpropIC(sp.weights, schrGradBuf, nx, ny, u0, 0);
          }
          const total = RES_POINTS + IC_POINTS;
          for (let i = 0; i < schrGradBuf.length; i++) schrGradBuf[i] /= total;
          schrPinnAdamStep(sp.weights, schrGradBuf, sp.adam, 0.002);
          frameLoss = batchLoss / total;
        } else if (useResidualHeat) {
          // Full PINN for the heat equation u_t = alpha * Laplacian(u).
          // Network input is (x_net, y_net, t_net) in [-1, 1]^3; physical
          // coords are phys = (net + 1)/2 in space and (net + 1)/2 * tMax
          // in time. Residual is computed from finite differences of the
          // network output; the network never sees u. Initial condition
          // at t_phys = 0 (t_net = -1) is the only place where
          // ground-truth u appears, and only as a supervised MSE term.
          const tMaxNow = Math.max(tMaxRef.current, 0.05);
          const alphaNow = alphaRef.current;
          const H_XY = 0.06;
          const H_T = 0.04;
          const MARGIN = 0.1;
          const RES_POINTS = 10;
          const IC_POINTS = 6;
          for (let b = 0; b < RES_POINTS; b++) {
            // Collocation points in the strict interior of the network
            // input domain so the 7-point stencil stays inside.
            const nx = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            const ny = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            const nt = -1 + 2 * (MARGIN + (1 - 2 * MARGIN) * Math.random());
            batchLoss += heatPinnBackpropResidual(
              hp.weights,
              heatGradBuf,
              nx,
              ny,
              nt,
              alphaNow,
              tMaxNow,
              H_XY,
              H_T,
            );
          }
          // Initial condition: at t_net = -1, supervise on u_0(x_phys, y_phys).
          // Sample the FREE INITIAL CONDITION u0Re, not the current u_t.
          for (let b = 0; b < IC_POINTS; b++) {
            const fx = Math.random();
            const fy = Math.random();
            const nx = fx * 2 - 1;
            const ny = fy * 2 - 1;
            // u0Re lives at the lattice; just sample directly, no interp
            const st = simRef.current;
            if (!st) continue;
            const i = Math.min(N - 1, Math.floor(fx * N));
            const j = Math.min(N - 1, Math.floor(fy * N));
            const u0 = st.u0Re[j * N + i];
            batchLoss += 5 * heatPinnBackpropIC(
              hp.weights,
              heatGradBuf,
              nx,
              ny,
              u0,
            );
          }
          const total = RES_POINTS + IC_POINTS;
          for (let i = 0; i < heatGradBuf.length; i++) heatGradBuf[i] /= total;
          heatPinnAdamStep(hp.weights, heatGradBuf, hp.adam, 0.002);
          frameLoss = batchLoss / total;
        } else if (useResidualPoisson) {
          // Real PINN residual loss on Poisson: network never sees u.
          // Interior collocation points contribute the residual term,
          // plus a small supervised weight pinning u = 0 on the boundary.
          const H_FD = 0.05;
          const INNER = 12;
          const BC_POINTS = 6;
          for (let b = 0; b < INNER; b++) {
            // Keep collocation points a safe margin away from the
            // boundary so the 5-point stencil stays inside the domain
            // in network-input [-1, 1] coords.
            const nx = -1 + 2 * (0.08 + 0.84 * Math.random());
            const ny = -1 + 2 * (0.08 + 0.84 * Math.random());
            const fx = (nx + 1) / 2;
            const fy = (ny + 1) / 2;
            const f = srcFn(fx, fy);
            batchLoss += sirenBackpropPoissonResidual(
              s.weights,
              gradBuf,
              nx,
              ny,
              f,
              H_FD,
            );
          }
          // BC: u = 0 at the four edges (Dirichlet)
          for (let b = 0; b < BC_POINTS; b++) {
            const side = b % 4;
            const t = Math.random() * 2 - 1;
            const bx = side === 0 ? -1 : side === 1 ? 1 : t;
            const by = side === 2 ? -1 : side === 3 ? 1 : t;
            batchLoss +=
              20 * sirenAccumulateGrad(s.weights, gradBuf, bx, by, 0);
          }
          for (let i = 0; i < gradBuf.length; i++)
            gradBuf[i] /= INNER + BC_POINTS;
          sirenAdamStep(s.weights, gradBuf, s.adam, 0.0025);
          frameLoss = batchLoss / (INNER + BC_POINTS);
        } else {
          // Supervised MSE against the spectral ground truth.
          for (let b = 0; b < BATCH; b++) {
            const x = Math.random();
            const y = Math.random();
            const g = sampleFn(x, y);
            batchLoss += sirenAccumulateGrad(
              s.weights,
              gradBuf,
              x * 2 - 1,
              y * 2 - 1,
              g,
            );
          }
          for (let i = 0; i < gradBuf.length; i++) gradBuf[i] /= BATCH;
          sirenAdamStep(s.weights, gradBuf, s.adam, 0.006);
          frameLoss = batchLoss / BATCH;
        }
      }
      setPinnIter((v) => v + ITERS_PER_TICK);
      setPinnLoss((hist) => {
        const next = hist.concat([frameLoss]);
        return next.length > 240 ? next.slice(next.length - 240) : next;
      });
      renderPinnRef.current();
    }, 30);
    return () => window.clearInterval(interval);
  }, [pinnTraining, ready]);

  // Re-render the PINN prediction when the user changes the ground-truth
  // field (new t, new IC, etc.) so the error view tracks the live target.
  // Re-render the PINN panes when any solver control that changes the
  // ground truth the NN is chasing flips. renderPinn is stable (reads
  // dynamic state through refs) so it is deliberately NOT in the dep
  // list — keeping it there would recreate it on every pinnLoss update
  // and trigger cascading effect re-runs.
  useEffect(() => {
    if (!pinnOpen || !ready) return;
    // If weights exist, render the prediction. Otherwise draw a placeholder
    // so the canvases aren't blank before training starts.
    if (sirenRef.current?.weights) {
      renderPinn();
    } else {
      const predC = pinnPredRef.current;
      const errC = pinnErrRef.current;
      if (predC && errC) {
        for (const c of [predC, errC]) {
          const ctx = c.getContext("2d");
          if (!ctx) continue;
          ctx.fillStyle = "#111827";
          ctx.fillRect(0, 0, c.width, c.height);
          ctx.fillStyle = "#4b5563";
          ctx.font = "7px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText("waiting", c.width / 2, c.height / 2);
        }
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pinnOpen, ready, t, ic, mode, modeKx, modeKy, alpha]);

  // Paint onto u0 then re-FFT.
  const dragging = useRef<boolean>(false);
  const paintValue = useRef<number>(1);

  const paintSpatial = useCallback(
    (clientX: number, clientY: number) => {
      const st = simRef.current;
      const canvas = spatialCanvasRef.current;
      if (!st || !canvas) return;
      const rect = canvas.getBoundingClientRect();
      const nx = (clientX - rect.left) / rect.width;
      const ny = (clientY - rect.top) / rect.height;
      if (nx < 0 || nx >= 1 || ny < 0 || ny >= 1) return;
      const cx = nx * N;
      const cy = ny * N;
      const radius = 5;
      for (
        let j = Math.max(0, Math.floor(cy - radius));
        j <= Math.min(N - 1, Math.ceil(cy + radius));
        j++
      ) {
        for (
          let i = Math.max(0, Math.floor(cx - radius));
          i <= Math.min(N - 1, Math.ceil(cx + radius));
          i++
        ) {
          const d2 =
            (i - cx) * (i - cx) + (j - cy) * (j - cy);
          if (d2 > radius * radius) continue;
          const fall = Math.exp(-d2 / (radius * radius));
          st.u0Re[j * N + i] =
            st.u0Re[j * N + i] + paintValue.current * 0.5 * fall;
        }
      }
      prepareInitialSpectrum(st);
      setT((v) => v + 1e-9);
    },
    [],
  );

  const onPointerDown = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      dragging.current = true;
      paintValue.current = e.shiftKey ? -1 : 1;
      paintSpatial(e.clientX, e.clientY);
    },
    [paintSpatial],
  );
  const onPointerMove = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!dragging.current) return;
      paintSpatial(e.clientX, e.clientY);
    },
    [paintSpatial],
  );
  const onPointerUp = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (dragging.current) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      dragging.current = false;
    },
    [],
  );

  const reset = useCallback(() => {
    const st = simRef.current;
    if (!st) return;
    fillIC(st.u0Re, ic, modeKx, modeKy);
    st.u0Im.fill(0);
    prepareInitialSpectrum(st);
    setT(0);
  }, [ic, modeKx, modeKy]);

  const characteristicTime = useMemo(() => {
    if (mode !== "heat") return null;
    return 1 / (alpha * (2 * Math.PI) ** 2);
  }, [mode, alpha]);

  const downloadPng = useCallback(() => {
    const canvas = spatialCanvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = `spectral-pde-${mode}-t${t.toFixed(3)}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }, [mode, t]);

  return (
    <div
      ref={rootRef}
      id="pde-explorer"
      className={
        "w-full bg-gray-950 border border-gray-800 p-3 sm:p-4 " +
        (isFullscreen
          ? "overflow-auto rounded-none"
          : "overflow-hidden rounded-xl")
      }
    >
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <div className="text-xs font-sans font-semibold text-gray-100">
            Spectral PDE explorer
          </div>
          <div className="text-[10px] font-sans text-gray-500">
            Four classical PDEs solved{" "}
            <em className="not-italic text-gray-400">exactly</em> in your
            browser · no time-stepping · one FFT per frame ·{" "}
            <span className="font-mono">[0, 1]²</span>{" "}
            <span className="font-mono">N = {N}</span>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <div className="font-mono text-[10px] text-gray-400">
            <span className="text-amber-400">t = {t.toFixed(4)}</span>
            {characteristicTime !== null && (
              <>
                {"  ·  "}
                <span title="characteristic decay time of lowest nonzero mode">
                  t_c = {characteristicTime.toFixed(4)}
                </span>
              </>
            )}
          </div>
          <button
            type="button"
            onClick={tourStep >= 0 ? stopTour : startTour}
            className={
              "rounded-md border px-2.5 py-1 text-[11px] font-sans transition-colors " +
              (tourStep >= 0
                ? "border-amber-500/60 bg-amber-500/15 text-amber-200"
                : "border-gray-700 bg-gray-950 text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5")
            }
            title="Auto-walkthrough of every mode and the neural-net fit"
          >
            {tourStep >= 0 ? "■ end tour" : "▶ guided tour"}
          </button>
          <button
            type="button"
            onClick={toggleFullscreen}
            className="rounded-md border border-gray-700 bg-gray-950 px-2.5 py-1 text-[11px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5 transition-colors"
            title="Enter fullscreen for recording or presentation"
          >
            {isFullscreen ? "⊠ exit" : "⛶ fullscreen"}
          </button>
        </div>
      </div>

      {/* Tour narration overlay */}
      {tourStep >= 0 &&
        tourStep < tourStepsRef.current.length &&
        (() => {
          const step = tourStepsRef.current[tourStep];
          const total = tourStepsRef.current.length;
          return (
            <div className="mb-3 rounded-md border border-amber-500/40 bg-amber-500/5 px-3 py-2">
              <div className="mb-1 flex items-baseline justify-between gap-2 font-mono text-[10px] uppercase tracking-wider text-amber-400">
                <span>
                  Tour · step {tourStep + 1} / {total}
                </span>
                <div className="flex items-center gap-2">
                  <div className="flex items-center gap-0.5">
                    <span className="mr-1 text-[9px] text-amber-500/80">
                      speed
                    </span>
                    {([0.5, 1, 2] as const).map((s) => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => setTourSpeed(s)}
                        className={
                          "rounded border px-1.5 py-0 text-[10px] transition-colors " +
                          (tourSpeed === s
                            ? "border-amber-400 bg-amber-500/15 text-amber-100"
                            : "border-gray-700 text-gray-400 hover:border-amber-400/60")
                        }
                        title={
                          s === 0.5
                            ? "half speed — for reading"
                            : s === 1
                              ? "normal speed"
                              : "double speed"
                        }
                      >
                        {s === 0.5 ? "slow" : s === 1 ? "1x" : "fast"}
                      </button>
                    ))}
                  </div>
                  <span className="text-gray-700">·</span>
                  <button
                    type="button"
                    onClick={() =>
                      setTourStep((v) => Math.max(0, v - 1))
                    }
                    className="rounded border border-gray-700 px-1.5 py-0 text-[10px] text-gray-300 hover:border-amber-400 hover:text-amber-200 disabled:opacity-30"
                    disabled={tourStep === 0}
                  >
                    ← prev
                  </button>
                  <button
                    type="button"
                    onClick={() => setTourStep((v) => v + 1)}
                    className="rounded border border-gray-700 px-1.5 py-0 text-[10px] text-gray-300 hover:border-amber-400 hover:text-amber-200"
                  >
                    next →
                  </button>
                </div>
              </div>
              <div className="font-sans text-[12px] font-semibold text-gray-100">
                {step.title}
              </div>
              <div className="mt-0.5 font-sans text-[11px] leading-snug text-gray-300">
                {step.body}
              </div>
              <div className="mt-1 h-0.5 w-full overflow-hidden rounded-full bg-amber-950/60">
                <div
                  key={tourStep}
                  className="h-full bg-amber-400/70"
                  style={{
                    animation: `pdeTourBar ${step.holdMs}ms linear forwards`,
                  }}
                />
              </div>
            </div>
          );
        })()}

      <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1 border-y border-gray-800 py-1 font-mono text-[10px] text-gray-500">
        <span
          title="Parseval identity error: should be ~machine epsilon if the FFT is correct."
          className={
            parsevalErr < 1e-8
              ? "text-emerald-400/90"
              : parsevalErr < 1e-4
                ? "text-amber-400/80"
                : "text-red-400/80"
          }
        >
          Parseval err = {parsevalErr.toExponential(1)}
        </span>
        <span className="text-gray-700">·</span>
        <span title="propagator + inverse FFT time per frame (EMA).">
          FFT {fftMs < 0.05 ? "<0.05" : fftMs.toFixed(2)} ms
        </span>
        <span className="text-gray-700">·</span>
        <span
          title="Fourier mode with the largest current energy, and its fraction of total."
        >
          dominant mode = ({dominantMode.kx}, {dominantMode.ky}) ·{" "}
          {(dominantMode.frac * 100).toFixed(1)}%
        </span>
        <span className="ml-auto flex items-center gap-2">
          <label className="flex cursor-pointer items-center gap-1 text-gray-400 hover:text-amber-300">
            <input
              type="checkbox"
              checked={showContours}
              onChange={(e) => setShowContours(e.target.checked)}
              className="h-3 w-3 accent-amber-500"
            />
            contours
          </label>
        </span>
      </div>

      {/* Plain-English "what is this" intro. Dismissible so a returning
          reader is not stuck reading the same paragraph. First-timers see
          it; repeat visitors can collapse it. */}
      <details className="mb-3 rounded-md border border-gray-800 bg-black/30 open:border-gray-700">
        <summary className="cursor-pointer list-none px-3 py-2 text-[11px] font-sans font-semibold text-amber-300 hover:text-amber-200 [&::-webkit-details-marker]:hidden">
          <span className="mr-1 text-gray-500 group-open:rotate-90">▸</span>
          What is this?
        </summary>
        <div className="space-y-2 border-t border-gray-800 px-3 py-2 text-[11px] font-sans leading-snug text-gray-300">
          <p>
            A live solver for four classical partial differential equations,
            running entirely in your browser. The left pane is the solution{" "}
            <Tex tex="u(x,y,t)" /> — think of it as temperature (heat mode),
            a transported field (advection), a wave function (Schrödinger),
            or the steady-state of a source (Poisson). The right pane is its
            Fourier spectrum <Tex tex="|\hat{u}(k,t)|" /> on a log scale.
            Both update together as you drag the time slider, switch PDE
            modes, or{" "}
            <Term title="Click and drag on the left pane to inject Gaussian blobs of 'heat' (positive values, bright amber) into the initial condition. Shift-drag subtracts. The current simulation state is replaced with an updated u_0 and the propagator restarts from t=0. Useful for exploring how arbitrary-shape initial conditions evolve without committing to a preset.">
              paint
            </Term>{" "}
            on the field.
          </p>
          <p>
            What makes it unusual: instead of stepping time forward in tiny
            numerical increments (the standard PDE-solver approach), this
            evaluates the{" "}
            <em className="not-italic text-gray-100">exact closed-form
            solution</em>{" "}
            at any time via a single Fourier multiplier and one inverse FFT
            per frame. That is why you can scrub time freely, including
            backwards (scrubbing past <Tex tex="t = 0" /> in heat mode
            reproduces the ill-posedness that motivates DDPM and the score
            models that learn{" "}
            <Tex tex="\nabla \log p_t" />).
          </p>
          <p className="text-gray-400">
            Try the <em className="not-italic text-amber-300">guided tour</em>{" "}
            button in the top-right to watch all four modes and the live
            neural-net fit without touching anything. Or click{" "}
            <em className="not-italic text-amber-300">▶</em> and start
            painting heat onto the field.
          </p>
        </div>
      </details>

      {/* Colormap legend: the single-accent amber palette is perceptual —
          viewers deserve to be told what value the color represents. */}
      <div className="mb-2 flex items-center gap-2 text-[10px] font-mono text-gray-500">
        <span className="uppercase tracking-wider">colormap</span>
        <span
          className="h-3 w-32 rounded-sm"
          style={{
            background:
              "linear-gradient(to right, rgb(4,4,10), rgb(30,12,24), rgb(78,22,26), rgb(158,58,20), rgb(234,140,20), rgb(254,230,140))",
          }}
          aria-hidden
        />
        <span>
          low <Tex tex="u(x,y,t)" /> → high
        </span>
        <span className="ml-auto text-gray-600">
          (amber = temperature / density / wave amplitude)
        </span>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        <div className="flex flex-col gap-1">
          <div className="flex items-baseline justify-between">
            <div className="text-[10px] font-sans uppercase tracking-wider text-gray-500">
              <Tex tex="u(x,y,t)" />
              <span className="ml-2">spatial</span>
            </div>
            <div className="text-[10px] font-sans text-gray-600">
              {mode === "heat"
                ? "diffuses"
                : mode === "advection"
                  ? "translates"
                  : mode === "schrodinger"
                    ? "disperses"
                    : "solves −Δu = f"}
            </div>
          </div>
          <div
            className="relative block"
            style={{ maxWidth: DISPLAY_PX, aspectRatio: "1 / 1" }}
          >
            <canvas
              ref={spatialCanvasRef}
              width={DISPLAY_PX}
              height={DISPLAY_PX}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerLeave={onPointerUp}
              style={{
                imageRendering: "pixelated",
                width: "100%",
                height: "100%",
                touchAction: "none",
                display: "block",
              }}
              className="select-none rounded-md border border-gray-800 cursor-crosshair"
            />
            {mode === "heat" &&
              t > 0.001 &&
              (() => {
                const sigma = Math.sqrt(2 * alpha * t);
                // Position the pill above the dashed ring; if the ring is
                // larger than ~35% of the canvas put it at bottom instead.
                const fracAbove = sigma < 0.32;
                const topPct = fracAbove
                  ? Math.max(3, 50 - sigma * 100 - 11)
                  : Math.min(88, 50 + sigma * 100 + 3);
                return (
                  <div
                    className="pointer-events-none absolute left-1/2 -translate-x-1/2 flex items-center gap-1.5 whitespace-nowrap rounded-md border border-sky-300/40 bg-gray-950/85 px-2 py-0.5 text-[11px] font-sans text-sky-100 shadow-sm backdrop-blur-sm"
                    style={{ top: `${topPct}%` }}
                  >
                    <Tex tex="\sigma = \sqrt{2\alpha t}" />
                    <span className="text-sky-300/80">=</span>
                    <span className="font-mono tabular-nums text-sky-50">
                      {sigma.toFixed(3)}
                    </span>
                  </div>
                );
              })()}
          </div>
          <div className="font-sans text-[10px] text-gray-500">
            click + drag to paint heat · shift+drag to erase · domain is periodic
          </div>
        </div>

        <div className="flex flex-col gap-1">
          <div className="flex items-baseline justify-between">
            <div className="text-[10px] font-sans uppercase tracking-wider text-gray-500">
              <Tex tex="|\hat{u}(k,t)|" />
              <span className="ml-2">log · DC centered</span>
            </div>
            <div className="text-[10px] font-sans text-gray-600">
              rings at{" "}
              <Tex tex="|k| = 8,\,16,\,32,\,48" />
            </div>
          </div>
          <canvas
            ref={fourierCanvasRef}
            width={DISPLAY_PX}
            height={DISPLAY_PX}
            style={{
              imageRendering: "pixelated",
              width: "100%",
              maxWidth: DISPLAY_PX,
              aspectRatio: "1 / 1",
            }}
            className="block rounded-md border border-gray-800"
          />
          <div className="font-sans text-[10px] text-gray-500">
            {mode === "heat" ? (
              <>
                each mode decays as{" "}
                <Tex tex="e^{-\alpha(2\pi)^2|k|^2 t}" />
                — high-<Tex tex="k" /> dies first
              </>
            ) : mode === "advection" ? (
              <>
                each mode rotates phase by{" "}
                <Tex tex="-2\pi\,(k\cdot v)\,t" />
                ; magnitude fixed
              </>
            ) : mode === "schrodinger" ? (
              <>
                dispersion relation{" "}
                <Tex tex="\omega(k) = |k|^2" /> — phase velocity{" "}
                <Tex tex="\propto |k|" />
              </>
            ) : (
              <>
                inverse Laplacian: high-<Tex tex="k" /> suppressed by{" "}
                <Tex tex="1/|k|^2" /> — Green's function in Fourier space
              </>
            )}
          </div>
        </div>
      </div>

      {mode !== "poisson" && (
        <div className="mt-3">
          <div className="mb-1 flex items-baseline justify-between gap-2 font-sans text-[10px] text-gray-500">
            <span className="uppercase tracking-wider">
              <Term title="The squared L2 norm of the field, normalised to its initial value. For the heat equation this shrinks (dissipation); for Schrödinger and advection it should stay at 1.0 (conservation laws).">
                energy
              </Term>{" "}
              &nbsp;
              <Tex tex="\|u(t)\|_2^{\,2} / \|u(0)\|_2^{\,2}" />
              <span className="ml-2 text-gray-600">log scale</span>
            </span>
            <span className="text-gray-600">
              {mode === "heat" ? (
                <>
                  expected slope{" "}
                  <Tex tex="\approx -2\alpha(2\pi)^2 |k_{\text{eff}}|^2" />
                </>
              ) : (
                <>
                  energy is conserved (propagator has unit modulus)
                </>
              )}
            </span>
          </div>
          <div
            className="relative block w-full rounded-md border border-gray-800 bg-gray-950"
            style={{
              maxWidth: ENERGY_W,
              aspectRatio: `${ENERGY_W} / ${ENERGY_H}`,
            }}
          >
            <canvas
              ref={energyCanvasRef}
              width={ENERGY_W}
              height={ENERGY_H}
              style={{
                position: "absolute",
                inset: 0,
                paddingLeft: 40,
                paddingRight: 8,
                display: "block",
                boxSizing: "border-box",
                width: "100%",
                height: "100%",
              }}
            />
            {[0, -1, -2, -3, -4, -5].map((yLog) => {
              const topPct =
                ((ENERGY_TOP_PAD + (-yLog / 5) * (ENERGY_H - ENERGY_TOP_PAD - ENERGY_BOT_PAD)) /
                  ENERGY_H) *
                100;
              return (
                <div
                  key={yLog}
                  className="pointer-events-none absolute left-1 flex -translate-y-1/2 items-center font-mono text-[11px] text-gray-300"
                  style={{ top: `${topPct}%`, width: 36 }}
                >
                  <Tex
                    tex={yLog === 0 ? "10^{0}" : `10^{${yLog}}`}
                  />
                </div>
              );
            })}
          </div>
        </div>
      )}
      {mode === "poisson" && (
        <div className="mt-3 rounded-md border border-gray-800 bg-black/30 px-2 py-2 text-[11px] font-sans text-gray-400">
          Poisson is time-independent — no energy evolution. The solution{" "}
          <Tex tex="u" /> shown is the exact Green's-function convolution of
          the current painted source <Tex tex="f" />. Paint more heat or pick
          a different preset to watch <Tex tex="u" /> update live.
        </div>
      )}

      <div className="mt-3 grid gap-3 md:grid-cols-[auto_1fr_1fr]">
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => setPlaying((v) => !v)}
            disabled={mode === "poisson"}
            className="rounded-md border border-gray-700 px-2 py-1 text-[11px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5 disabled:opacity-40"
          >
            {playing ? "⏸ pause" : "▶ play"}
          </button>
          <button
            type="button"
            onClick={reset}
            className="rounded-md border border-gray-700 px-2 py-1 text-[11px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5"
          >
            ↺ reset
          </button>
          <button
            type="button"
            onClick={downloadPng}
            className="rounded-md border border-gray-700 px-2 py-1 text-[11px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5"
            title="download current spatial frame as PNG"
          >
            ⇣ png
          </button>
          <button
            type="button"
            onClick={copyShareURL}
            className="rounded-md border border-gray-700 px-2 py-1 text-[11px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5"
            title="copy a permalink that reproduces this exact configuration"
          >
            {copied ? "✓ copied" : "🔗 share"}
          </button>
        </div>
        <div>
          <div className="mb-0.5 flex items-baseline justify-between">
            <span className="text-[10px] font-sans uppercase tracking-wider text-gray-500">
              time t
            </span>
            <span className="font-mono text-[10px] text-amber-400">
              {t.toFixed(4)}
            </span>
          </div>
          <input
            type="range"
            min={-0.05}
            max={tMax}
            step={0.0005}
            value={t}
            onChange={(e) => {
              setPlaying(false);
              setT(parseFloat(e.target.value));
            }}
            className="w-full accent-amber-500"
          />
          <div className="mt-0.5 flex justify-between font-mono text-[9px] text-gray-600">
            <span>−0.05 (reverse)</span>
            <button
              type="button"
              onClick={() => setTMax((v) => (v < 1 ? v * 2 : 0.4))}
              className="hover:text-amber-400"
              title="cycle time range"
            >
              max = {tMax}
            </button>
          </div>
        </div>
        <div>
          <div className="mb-0.5 flex items-baseline justify-between">
            <span
              className="text-[10px] font-sans uppercase tracking-wider text-gray-500"
              title={mode === "heat" ? "Thermal diffusivity: higher α means faster heat dissipation. Controls the rate exp(-α|k|²t) at which Fourier modes decay." : undefined}
            >
              {mode === "heat"
                ? "diffusivity α"
                : mode === "advection"
                  ? "|v| fixed 0.67"
                  : mode === "schrodinger"
                    ? "dispersion scale"
                    : "(Poisson is time-independent)"}
            </span>
            {mode === "heat" && (
              <span className="font-mono text-[10px] text-amber-400">
                {alpha.toFixed(4)}
              </span>
            )}
          </div>
          <input
            type="range"
            min={0.001}
            max={0.08}
            step={0.0005}
            value={alpha}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
            disabled={mode !== "heat"}
            className="w-full accent-amber-500 disabled:opacity-40"
          />
          <div className="mt-0.5 flex justify-between font-mono text-[9px] text-gray-600">
            <span>0.001</span>
            <span>0.08</span>
          </div>
        </div>
      </div>

      <div className="mt-3 grid gap-3 md:grid-cols-[1fr_1fr]">
        <div>
          <div className="mb-1 text-[10px] font-sans uppercase tracking-wider text-gray-500">
            PDE archetype
          </div>
          <div className="grid grid-cols-2 gap-1 md:grid-cols-4">
            {(
              [
                ["heat", "Heat", "parabolic"],
                ["advection", "Advection", "hyperbolic"],
                ["schrodinger", "Schrödinger", "dispersive"],
                ["poisson", "Poisson", "elliptic"],
              ] as const
            ).map(([key, label, kind]) => (
              <button
                key={key}
                type="button"
                onClick={() => setMode(key)}
                className={
                  "rounded-md border px-2 py-1 text-left transition-colors " +
                  (mode === key
                    ? "border-amber-500/60 bg-amber-500/10 text-amber-200"
                    : "border-gray-800 bg-gray-950 text-gray-400 hover:border-gray-700")
                }
              >
                <div className="text-[10px] font-sans font-semibold">
                  {label}
                </div>
                <div className="font-mono text-[9px] text-gray-500">
                  {kind}
                </div>
              </button>
            ))}
          </div>
          <div className="mt-1 rounded-md border border-gray-800 bg-black/40 px-2 py-1 text-[11px] text-gray-200">
            {mode === "heat" && (
              <Tex tex="\hat{u}(k,t) \;=\; \hat{u}(k,0)\,e^{-\alpha\,(2\pi)^2|k|^2 t}" />
            )}
            {mode === "advection" && (
              <Tex tex="\hat{u}(k,t) \;=\; \hat{u}(k,0)\,e^{-i\,2\pi(k\cdot v)t},\; v=(0.6,0.3)" />
            )}
            {mode === "schrodinger" && (
              <Tex tex="\hat{u}(k,t) \;=\; \hat{u}(k,0)\,e^{-i\,(2\pi)^2|k|^2 t}\;;\; \text{shown: } |u(x,t)|" />
            )}
            {mode === "poisson" && (
              <Tex tex="-\Delta u = f \;\Longrightarrow\; \hat{u}(k) = \hat{f}(k) / (4\pi^2|k|^2),\; \hat{u}(0)=0" />
            )}
          </div>
        </div>

        <div>
          <div className="mb-1 text-[10px] font-sans uppercase tracking-wider text-gray-500">
            <Term title="The field u(x,y,0) from which the PDE evolves. Each option tests a different spectral mix: 'spot' is a single smooth bump (narrow spectrum), 'box' has sharp edges (heavy high-k content, good for seeing high frequencies die), 'mode' is a single pure Fourier mode (decays at exactly its own rate), 'noise' is broadband.">
              initial condition
            </Term>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                ["gaussian", "spot", "Narrow Gaussian bump. Smooth spectrum, peaked near k=0, decays cleanly."],
                ["twin-peaks", "twin", "Two Gaussian bumps. Same smoothness, non-trivial correlation structure."],
                ["sharp-square", "box", "Binary square indicator. Heavy high-k content — watch the rings darken first as sharp edges smooth."],
                ["letter-a", "letter A", "Drawn letter A. Natural-looking spectrum with mixed low and high frequencies."],
                ["pure-mode", "mode", "A single Fourier mode sin(2π k_x x) sin(2π k_y y). Decays at the exact rate exp(-α(2π)²(k_x²+k_y²)t)."],
                ["noise", "noise", "Uniform random noise. Broadband spectrum; tests generic behavior."],
              ] as const
            ).map(([key, label, tip]) => (
              <button
                key={key}
                type="button"
                onClick={() => setIc(key)}
                title={tip}
                className={
                  "rounded-md border px-1 py-1 text-[10px] font-sans transition-colors " +
                  (ic === key
                    ? "border-amber-500/60 bg-amber-500/10 text-amber-200"
                    : "border-gray-800 bg-gray-950 text-gray-400 hover:border-gray-700")
                }
              >
                {label}
              </button>
            ))}
          </div>
          {ic === "pure-mode" && (
            <div className="mt-2 grid grid-cols-2 gap-2">
              <div>
                <div className="font-mono text-[9px] text-gray-500">
                  k_x = {modeKx}
                </div>
                <input
                  type="range"
                  min={0}
                  max={16}
                  step={1}
                  value={modeKx}
                  onChange={(e) =>
                    setModeKx(parseInt(e.target.value, 10))
                  }
                  className="w-full accent-amber-500"
                />
              </div>
              <div>
                <div className="font-mono text-[9px] text-gray-500">
                  k_y = {modeKy}
                </div>
                <input
                  type="range"
                  min={0}
                  max={16}
                  step={1}
                  value={modeKy}
                  onChange={(e) =>
                    setModeKy(parseInt(e.target.value, 10))
                  }
                  className="w-full accent-amber-500"
                />
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="mt-3 rounded-md border border-gray-800 bg-black/40 p-2">
        <div className="mb-1 text-[10px] font-sans uppercase tracking-wider text-amber-300">
          {mode === "heat"
            ? "why ML cares about this equation"
            : mode === "advection"
              ? "why flow matching looks like this"
              : mode === "schrodinger"
                ? "why dispersive PDEs behave like this"
                : "why elliptic solvers underlie so much of ML"}
        </div>
        <ul className="list-disc space-y-1.5 pl-4 text-[11px] font-sans leading-snug text-gray-300">
          {mode === "heat" && (
            <>
              <li>
                Gaussian blur with radius <Tex tex="\sigma" /> is this
                simulation at <Tex tex="t = \sigma^2 / (2\alpha)" />. Scale space
                in computer vision (Witkin 1983) is the heat equation in disguise.
              </li>
              <li>
                The DDPM / score-SDE forward process diffuses the data density{" "}
                <Tex tex="p_t" />. Every Fourier mode decays as{" "}
                <Tex tex="e^{-\alpha|k|^2 t}" /> — high-frequency detail dies
                first. Watch the letter A collapse into a blob. This is what
                Gaussian noise does to real images.
              </li>
              <li>
                Scrub time backward. Each mode is now multiplied by{" "}
                <Tex tex="e^{+\alpha|k|^2 t}" />, and high-
                <Tex tex="k" /> modes blow up exponentially. This is why
                naive reverse diffusion is ill-posed and a learned score{" "}
                <Tex tex="\nabla \log p_t" /> is required to stay on the data
                manifold (Anderson 1982; Song 2021).
              </li>
              <li>
                A Fourier Neural Operator layer is this solver with the
                radial multiplier <em>learned</em> rather than closed-form
                (Li et al. 2021). The attenuation visible in the{" "}
                <Tex tex="|\hat{u}(k)|" /> pane is the target those layers
                learn to reproduce.
              </li>
            </>
          )}
          {mode === "advection" && (
            <>
              <li>
                Advection is first-order transport. Each{" "}
                <Tex tex="\hat{u}(k)" /> is rotated in phase, never
                attenuated — energy conserved exactly.
              </li>
              <li>
                Continuous normalizing flows and flow-matching models fit
                exactly this transport equation:{" "}
                <Tex tex="\partial_t \rho + \nabla\!\cdot(\rho v)=0" />.
                The learned velocity field replaces the constant{" "}
                <Tex tex="v" /> here.
              </li>
              <li>
                Watch the Fourier pane: magnitudes are frozen because{" "}
                <Tex tex="|e^{-i\theta}|=1" />. Only phase rotates. This is
                the symmetry FNO layers preserve exactly.
              </li>
            </>
          )}
          {mode === "schrodinger" && (
            <>
              <li>
                The free Schrödinger equation is the canonical dispersive
                PDE. Different wavenumbers rotate phase at rates{" "}
                <Tex tex="\propto |k|^2" />, so wave packets spread without
                dissipation. Energy is conserved exactly.
              </li>
              <li>
                Mathematical cousin of heat via Wick rotation{" "}
                <Tex tex="t \to it" />: parabolic smoothing (real{" "}
                <Tex tex="\alpha" />) versus dispersive rotation (imaginary{" "}
                <Tex tex="\alpha" />).
              </li>
              <li>
                QM-adjacent ML models — neural wavefunctions, variational
                Monte Carlo for fermions — simulate this propagator exactly.
              </li>
            </>
          )}
          {mode === "poisson" && (
            <>
              <li>
                Paint a source with click-drag: the solution{" "}
                <Tex tex="u" /> updates instantly. This is the Green's
                function of <Tex tex="-\Delta" /> acting on the painted{" "}
                <Tex tex="f" />.
              </li>
              <li>
                Every score network in diffusion learns{" "}
                <Tex tex="\nabla \log p_t" />, the gradient of a potential
                whose Laplacian relates to the data distribution. Poisson
                machinery (Green's functions, elliptic regularity) is the
                underlying object.
              </li>
              <li>
                Laplacian Eigenmaps (Belkin & Niyogi 2003), diffusion maps,
                and spectral clustering all invert <Tex tex="-\Delta" /> on
                a graph. You are watching the continuum version of exactly
                that operator.
              </li>
              <li>
                FNO's flagship benchmarks are Darcy-flow and Poisson on
                perturbed domains. Here the solve is closed-form via{" "}
                <Tex tex="1/|k|^2" /> — FNO learns an analogous radial
                response on irregular domains.
              </li>
            </>
          )}
        </ul>
      </div>

      <div className="mt-3 grid gap-3 text-[11px] font-sans leading-snug md:grid-cols-[1fr_1fr_1fr]">
        <div className="rounded-md border border-gray-800 bg-black/30 px-2 py-2">
          <div className="mb-1 font-semibold uppercase tracking-wider text-[9px] text-amber-400">
            What the left pane shows
          </div>
          <p className="text-gray-400">
            The field <Tex tex="u(x,y,t)" /> on the periodic square{" "}
            <Tex tex="[0,1]^2" />, rendered directly from the current solution.
            Paint heat with click-drag; shift-drag erases. Edges wrap around.
          </p>
        </div>
        <div className="rounded-md border border-gray-800 bg-black/30 px-2 py-2">
          <div className="mb-1 font-semibold uppercase tracking-wider text-[9px] text-amber-400">
            What the right pane shows
          </div>
          <p className="text-gray-400">
            The log-magnitude Fourier spectrum{" "}
            <Tex tex="\log|\hat{u}(k,t)|" />, with{" "}
            <Term title="DC = zero-frequency component, i.e. the spatial mean of the field. 'DC centered' means we shift the FFT output so k=0 sits at the image center instead of the corner.">
              DC centered
            </Term>{" "}
            so <Tex tex="k=0" /> sits at the middle.{" "}
            <Term title="Circles of constant spatial frequency magnitude. |k|=8 means wavelength 1/8 of the domain. Higher |k| = finer detail. When the heat equation runs forward, these outer rings darken first because high-frequency modes decay as exp(-α|k|²t).">
              Rings
            </Term>{" "}
            mark <Tex tex="|k|=8,16,32,48" />.
          </p>
        </div>
        <div className="rounded-md border border-gray-800 bg-black/30 px-2 py-2">
          <div className="mb-1 font-semibold uppercase tracking-wider text-[9px] text-amber-400">
            Try this
          </div>
          <ul className="list-disc space-y-0.5 pl-4 text-gray-400">
            <li>Scrub time past 0 into negative values</li>
            <li>Switch to <em>mode</em> IC and slide <Tex tex="k_x,k_y" /></li>
            <li>Paint, then press ▶</li>
          </ul>
        </div>
      </div>

      <div
        className={
          "mt-3 rounded-md border p-3 transition-colors " +
          (pinnOpen
            ? "border-amber-500/40 bg-amber-500/[0.04]"
            : "border-gray-800 bg-black/30")
        }
      >
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <div className="max-w-3xl">
            <div className="mb-1 flex items-baseline gap-2">
              <span className="text-[11px] font-sans font-semibold text-gray-100">
                Can a neural net learn what the FFT just computed?
              </span>
              <span className="rounded-sm border border-gray-700 px-1 py-0.5 font-mono text-[9px] text-gray-400">
                SIREN 2→24→24→1 · <Tex tex="\omega_0 = 30" />
              </span>
            </div>
            <div className="space-y-1 text-[11px] font-sans leading-snug text-gray-300">
              <p>
                A tiny neural network (two hidden layers, sine activations)
                trains live to match the exact solver's output. Press{" "}
                <em className="not-italic text-amber-300">▶ train</em> and
                watch the prediction improve, the error heatmap shrink, and
                the loss curve decay on a log axis.
              </p>
              <p className="text-gray-500">
                The point: exact solvers give machine-precision answers in
                microseconds; a learned approximator converges slowly to a
                few-percent RMS and stops there — limited by its ~1,200
                parameters, not by compute. This is the honest baseline
                neural PDE methods fight against on easy problems, and the
                reason they only win on inverse problems or high-dimensional
                domains where classical solvers can't go.
              </p>
              <p className="text-gray-600">
                This demo fits a supervised target. A true{" "}
                <em className="not-italic">PINN</em> (Raissi 2019) swaps the
                target for the PDE residual{" "}
                <Tex tex="u_t - \alpha\,\Delta u" /> and never sees ground
                truth; it needs autograd for second derivatives, which is
                heavier than what runs here. The PINN failure modes appear
                later on this page.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setPinnOpen((v) => !v)}
            className="rounded-md border border-gray-700 px-2 py-1 text-[10px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5"
          >
            {pinnOpen ? "hide" : "show demo"}
          </button>
        </div>
        {pinnOpen && (
          <>
            {/* "Target" badge — makes the cause-effect visible: change the
                solver mode or time and the NN is now chasing a different
                field. */}
            <div className="mb-2 flex flex-wrap items-center gap-2 rounded-md border border-amber-500/30 bg-amber-500/5 px-2.5 py-1.5 font-mono text-[10px] text-amber-200">
              <span className="font-sans uppercase tracking-wider text-amber-400/80">
                target
              </span>
              <span className="rounded bg-black/40 px-1.5 py-0.5">
                {mode}
              </span>
              <span className="text-amber-400/60">·</span>
              <span>
                t = <span className="tabular-nums">{t.toFixed(3)}</span>
              </span>
              {mode === "heat" && (
                <>
                  <span className="text-amber-400/60">·</span>
                  <span>
                    α = <span className="tabular-nums">{alpha.toFixed(3)}</span>
                  </span>
                </>
              )}
              <span className="text-amber-400/60">·</span>
              <span>
                IC = {ic}
              </span>
              <span className="ml-auto text-amber-400/70">
                Reset button clears weights. Control changes do not retrain.
              </span>
            </div>

            {/* Objective toggle: supervised MSE vs real PDE-residual PINN.
                Residual mode is only valid for Poisson (the one equation
                whose residual is checkable from spatial derivatives only). */}
            <div className="mb-2 flex flex-wrap items-center gap-2 text-[10px] font-sans text-gray-400">
              <span className="uppercase tracking-wider text-gray-500">
                objective
              </span>
              <div className="flex gap-1">
                <button
                  type="button"
                  onClick={() => setPinnObjective("supervised")}
                  title="Fit the spectral solution with MSE. This is NOT a PINN — it memorises the Fourier output. Shown for contrast only."
                  className={
                    "rounded border px-2 py-0.5 text-[11px] transition-colors " +
                    (pinnObjective === "supervised"
                      ? "border-amber-500/60 bg-amber-500/10 text-amber-200"
                      : "border-gray-700 text-gray-400 hover:border-gray-600")
                  }
                >
                  fit spectral (not a PINN)
                </button>
                <button
                  type="button"
                  onClick={() => setPinnObjective("residual")}
                  className={
                    "rounded border px-2 py-0.5 text-[11px] transition-colors " +
                    (pinnObjective === "residual"
                      ? "border-amber-500/60 bg-amber-500/10 text-amber-200"
                      : "border-gray-700 text-gray-400 hover:border-gray-600")
                  }
                  title={
                    mode === "heat"
                      ? "Full PINN for u_t = α Δu. 3D-input SIREN; u_t and Laplacian via finite differences; IC supervised at t=0."
                      : mode === "poisson"
                      ? "Train on −Δu = f residual. 2D-input SIREN; network sees only the source f and zero Dirichlet BCs."
                      : mode === "advection"
                      ? "Full PINN for u_t + v·∇u = 0. 3D-input SIREN; u_t and ∇u via finite differences; IC supervised at t=0."
                      : "Full PINN for i u_t = −Δu on complex u. 3D-input SIREN with 2 output heads (u_r, u_i); residual from |−u_i,t + Δu_r|² + |u_r,t + Δu_i|²; IC u_r = u_0, u_i = 0 at t=0."
                  }
                >
                  {mode === "heat" ? (
                    <>
                      PDE residual{" "}
                      <Tex tex="\|u_t - \alpha\,\Delta u\|^2" />
                    </>
                  ) : mode === "poisson" ? (
                    <>
                      PDE residual{" "}
                      <Tex tex="\|-\Delta u - f\|^2" />
                    </>
                  ) : mode === "advection" ? (
                    <>
                      PDE residual{" "}
                      <Tex tex="\|u_t + v\cdot\nabla u\|^2" />
                    </>
                  ) : (
                    <>
                      PDE residual (Schrödinger, complex, 2 heads)
                    </>
                  )}
                </button>
              </div>
              <span className="text-gray-500">
                {pinnObjective === "residual" && mode === "heat" ? (
                  <>
                    minimising <Tex tex="\|u_t - \alpha \Delta u\|^2" /> with
                    finite differences on a 3D-input SIREN + supervised IC at{" "}
                    <Tex tex="t = 0" />
                  </>
                ) : pinnObjective === "residual" && mode === "advection" ? (
                  <>
                    minimising <Tex tex="\|u_t + v \cdot \nabla u\|^2" /> with
                    finite differences;{" "}
                    <Tex tex="v = (0.6, 0.3)" />; supervised IC at{" "}
                    <Tex tex="t = 0" />
                  </>
                ) : pinnObjective === "residual" && mode === "schrodinger" ? (
                  <>
                    complex output{" "}
                    <Tex tex="(u_r, u_i)" />; minimising{" "}
                    <Tex tex="|-u_{i,t} + \Delta u_r|^2 + |u_{r,t} + \Delta u_i|^2" />{" "}
                    + IC losses
                  </>
                ) : pinnObjective === "residual" && mode === "poisson" ? (
                  <>
                    minimising <Tex tex="\|-\Delta u_\theta - f\|^2" /> with
                    finite-difference Laplacian + zero Dirichlet BC
                  </>
                ) : (
                  <>
                    minimising{" "}
                    <Tex tex="(u_\theta - u_{\mathrm{spectral}})^2" /> at random
                    collocation points
                  </>
                )}
              </span>
            </div>
          <div className="grid gap-3 md:grid-cols-[auto_auto_1fr] md:items-start">
            <div className="flex flex-col gap-1">
              <div className="text-[9px] font-sans uppercase tracking-wider text-gray-500">
                SIREN prediction
              </div>
              <canvas
                ref={pinnPredRef}
                width={48}
                height={48}
                style={{
                  imageRendering: "pixelated",
                  width: 140,
                  height: 140,
                }}
                className="rounded-sm border border-gray-800"
              />
            </div>
            <div className="flex flex-col gap-1">
              <div className="text-[9px] font-sans uppercase tracking-wider text-gray-500">
                error: SIREN − spectral
              </div>
              <canvas
                ref={pinnErrRef}
                width={48}
                height={48}
                style={{
                  imageRendering: "pixelated",
                  width: 140,
                  height: 140,
                }}
                className="rounded-sm border border-gray-800"
              />
              <div className="font-mono text-[9px] text-gray-500">
                {pinnIter > 0
                  ? `RMS err = ${pinnErr.toExponential(2)} · iters = ${pinnIter}`
                  : "press ▶ train to start"}
              </div>
            </div>
            <div className="flex flex-col gap-1">
              <div className="flex items-baseline justify-between">
                <span className="text-[9px] font-sans uppercase tracking-wider text-gray-500">
                  training loss (log)
                </span>
                <div className="flex gap-1">
                  <button
                    type="button"
                    onClick={() => setPinnTraining((v) => !v)}
                    className="rounded-md border border-gray-700 px-2 py-0.5 text-[10px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5"
                  >
                    {pinnTraining ? "⏸ pause" : "▶ train"}
                  </button>
                  <button
                    type="button"
                    onClick={resetPinn}
                    className="rounded-md border border-gray-700 px-2 py-0.5 text-[10px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5"
                  >
                    ↺
                  </button>
                </div>
              </div>
              <canvas
                ref={pinnLossRef}
                width={300}
                height={140}
                style={{ width: "100%", maxWidth: 300, height: 140 }}
                className="rounded-sm border border-gray-800"
              />
              <div className="font-sans text-[10px] leading-snug text-gray-500">
                {pinnObjective === "residual" && mode === "heat" ? (
                  <>
                    Loss:{" "}
                    <Tex tex="\mathcal{L}(\theta) = \mathbb{E}\!\big\|u_{\theta,t} - \alpha\,\Delta u_\theta\big\|^2 + 5\,\mathbb{E}\!\big(u_\theta(x,y,0) - u_0(x,y)\big)^2" />
                    . Adam, <Tex tex="\eta = 2\mathrm{e}{-3}" />, 10
                    collocation points + 6 IC points per step, 7-point
                    finite-difference stencil. Convergence is slow and noisy
                    by design — this is the honest PINN dynamic.
                  </>
                ) : pinnObjective === "residual" && mode === "advection" ? (
                  <>
                    Loss:{" "}
                    <Tex tex="\mathcal{L}(\theta) = \mathbb{E}\!\big\|u_{\theta,t} + v \cdot \nabla u_\theta\big\|^2 + 5\,\mathbb{E}\!\big(u_\theta(x,y,0) - u_0(x,y)\big)^2" />
                    . Adam, <Tex tex="\eta = 2\mathrm{e}{-3}" />, 12 collocation
                    + 6 IC points per step. 3-point stencil for first
                    derivatives. Transport is first-order so convergence is
                    faster than heat.
                  </>
                ) : pinnObjective === "residual" && mode === "schrodinger" ? (
                  <>
                    Loss:{" "}
                    <Tex tex="\mathcal{L}(\theta) = \mathbb{E}\!\big\|{-}u_{\theta,i,t} + \Delta u_{\theta,r}\big\|^2 + \mathbb{E}\!\big\|u_{\theta,r,t} + \Delta u_{\theta,i}\big\|^2 + 5\,\mathbb{E}\!\big((u_{\theta,r}{-}u_0)^2 + u_{\theta,i}^2\big)" />
                    . Net outputs <Tex tex="(u_r, u_i)" /> via a shared
                    trunk + two heads. Adam,{" "}
                    <Tex tex="\eta = 2\mathrm{e}{-3}" />, 8 collocation + 6 IC
                    points per step.
                  </>
                ) : pinnObjective === "residual" && mode === "poisson" ? (
                  <>
                    Loss:{" "}
                    <Tex tex="\mathcal{L}(\theta) = \mathbb{E}\!\big(\!-\!\Delta u_\theta - f\big)^2 + 20\,\mathbb{E}_{\partial}\,u_\theta^2" />
                    . Adam, <Tex tex="\eta = 2.5\mathrm{e}{-3}" />, 12
                    interior collocation points + 6 boundary points per
                    step, 5-point Laplacian. Network sees only the source{" "}
                    <Tex tex="f" /> (the current painted IC).
                  </>
                ) : (
                  <>
                    Loss:{" "}
                    <Tex tex="\mathcal{L}(\theta) = \mathbb{E}_{(x,y)\sim U([0,1]^2)}\big(f_\theta(x,y) - u(x,y,t)\big)^2" />
                    . Adam, <Tex tex="\eta = 6\mathrm{e}{-3}" />, batch = 64,
                    manual backprop through sinusoidal activations. Expect
                    convergence to a few-percent RMS within 1000 iterations;
                    the error never reaches machine epsilon because the
                    network has ~1,200 parameters.
                  </>
                )}
              </div>
            </div>
          </div>
          </>
        )}
      </div>

      <p className="mt-3 font-sans text-xs font-semibold text-muted text-center">
        Spectral 2D solver · 128² grid · radix-2 FFT · closed-form propagator.
        Space = play/pause · R = reset · 1–4 = mode · C = contours · F =
        fullscreen · 🔗 share permalinks.
      </p>
      <p className="mt-1 flex flex-wrap items-center justify-center gap-x-2 gap-y-1 text-center font-mono text-[10px] text-gray-600">
        <span>
          Robby Sneiderman ·{" "}
          <a
            href="https://github.com/Robby955"
            target="_blank"
            rel="noopener noreferrer"
            className="underline decoration-gray-700 underline-offset-2 hover:text-gray-400"
          >
            @Robby955
          </a>
        </span>
        <span className="text-gray-700">·</span>
        <a
          href="https://github.com/Robby955/spectral-pde-lab/blob/main/src/components/diagrams/heat-equation-2d.tsx"
          target="_blank"
          rel="noopener noreferrer"
          className="underline decoration-gray-700 underline-offset-2 hover:text-gray-400"
          title="Read the source of this component on GitHub"
        >
          view source
        </a>
        <span className="text-gray-700">·</span>
        <a
          href="https://github.com/Robby955/spectral-pde-lab/issues/new?labels=bug,pde-explorer&title=PDE+explorer%3A+"
          target="_blank"
          rel="noopener noreferrer"
          className="underline decoration-gray-700 underline-offset-2 hover:text-gray-400"
          title="Report a math error or bug on GitHub"
        >
          report an issue
        </a>
      </p>
    </div>
  );
}
