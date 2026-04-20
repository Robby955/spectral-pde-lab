"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

/**
 * NTK spectrum live view.
 *
 * Wang, Teng, Perdikaris (arXiv:2001.04536, 2021) showed that the PINN
 * pathology is a spectral-gap problem: the neural tangent kernels of the
 * data-fitting loss and the PDE-residual loss have eigenvalue spectra
 * separated by orders of magnitude. This component visualises that gap live.
 *
 * Setup.
 *   Target:       u''(x) = f(x) on [-1, 1], Dirichlet u(-1) = u(+1) = 0.
 *   Network:      tiny SIREN 1 -> H -> H -> 1, H = 12.
 *   Data NTK:     K_uu[i,j] = <grad_theta u(x_i), grad_theta u(x_j)> at
 *                 M sample points on the data collocation set.
 *   PDE NTK:      K_rr[i,j] = <grad_theta r(x_i), grad_theta r(x_j)> where
 *                 r(x) = u''(x) - f(x), and u''(x) is computed by finite
 *                 differences of the network output.
 *
 * Every tick we:
 *   1. Take an Adam step on the sum of data- and PDE-loss.
 *   2. Recompute K_uu and K_rr on a small fixed sample.
 *   3. Diagonalize them (12 x 12 symmetric) via a Jacobi rotation.
 *   4. Plot the sorted eigenvalues on a shared log scale.
 *
 * The data eigenvalues cluster within a narrow range; the PDE eigenvalues
 * spread across many decades. This is the spectral fingerprint of PINN
 * training pathology.
 *
 * Robby Sneiderman (@Robby955) for TheoremPath.
 */

// ---------------------------------------------------------------------------
// Inline KaTeX wrapper.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Tiny SIREN with manual Jacobian-vector product. H = 12 so the NTK is a
// 12 x 12 matrix we can eigendecompose cheaply.
// ---------------------------------------------------------------------------
const NTK_H = 12;
const NTK_M = 10; // sample points for the NTK
const NTK_FD_H = 1e-3;

type NtkNet = {
  W1: Float64Array;
  b1: Float64Array;
  W2: Float64Array;
  b2: Float64Array;
  W3: Float64Array;
  b3: Float64Array;
};

function createNtkNet(): NtkNet {
  const unif = (bound: number, n: number) => {
    const a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = (Math.random() * 2 - 1) * bound;
    return a;
  };
  const omega0 = 30;
  const bound2 = Math.sqrt(6 / NTK_H) / omega0;
  return {
    W1: unif(1, NTK_H),
    b1: unif(1, NTK_H),
    W2: unif(bound2, NTK_H * NTK_H),
    b2: unif(bound2, NTK_H),
    W3: unif(bound2, NTK_H),
    b3: new Float64Array(1),
  };
}

function countNtkParams(): number {
  return (
    NTK_H + NTK_H + NTK_H * NTK_H + NTK_H + NTK_H + 1
  );
}

const OMEGA0 = 30;

function ntkForward(
  net: NtkNet,
  x: number,
): { out: number; z1: Float64Array; h1: Float64Array; z2: Float64Array; h2: Float64Array } {
  const z1 = new Float64Array(NTK_H);
  const h1 = new Float64Array(NTK_H);
  for (let i = 0; i < NTK_H; i++) {
    z1[i] = OMEGA0 * (net.W1[i] * x + net.b1[i]);
    h1[i] = Math.sin(z1[i]);
  }
  const z2 = new Float64Array(NTK_H);
  const h2 = new Float64Array(NTK_H);
  for (let i = 0; i < NTK_H; i++) {
    let s = net.b2[i];
    for (let j = 0; j < NTK_H; j++) s += net.W2[i * NTK_H + j] * h1[j];
    z2[i] = OMEGA0 * s;
    h2[i] = Math.sin(z2[i]);
  }
  let out = net.b3[0];
  for (let i = 0; i < NTK_H; i++) out += net.W3[i] * h2[i];
  return { out, z1, h1, z2, h2 };
}

// Compute dL/dtheta for a scalar output loss dL/dout = 1. I.e., return
// grad_theta u(x) as a flat vector.
function ntkGradOut(net: NtkNet, x: number, out: Float64Array): void {
  const { z1, h1, z2, h2 } = ntkForward(net, x);
  // Flat offsets
  const oW1 = 0;
  const ob1 = oW1 + NTK_H;
  const oW2 = ob1 + NTK_H;
  const ob2 = oW2 + NTK_H * NTK_H;
  const oW3 = ob2 + NTK_H;
  const ob3 = oW3 + NTK_H;
  const dOut = 1;
  const dh2 = new Float64Array(NTK_H);
  for (let i = 0; i < NTK_H; i++) {
    out[oW3 + i] = dOut * h2[i];
    dh2[i] = dOut * net.W3[i];
  }
  out[ob3] = dOut;
  const dz2 = new Float64Array(NTK_H);
  for (let i = 0; i < NTK_H; i++) {
    dz2[i] = dh2[i] * Math.cos(z2[i]) * OMEGA0;
  }
  const dh1 = new Float64Array(NTK_H);
  for (let i = 0; i < NTK_H; i++) {
    for (let j = 0; j < NTK_H; j++) {
      out[oW2 + i * NTK_H + j] = dz2[i] * h1[j];
      dh1[j] += dz2[i] * net.W2[i * NTK_H + j];
    }
    out[ob2 + i] = dz2[i];
  }
  for (let i = 0; i < NTK_H; i++) {
    const dz1 = dh1[i] * Math.cos(z1[i]) * OMEGA0;
    out[oW1 + i] = dz1 * x;
    out[ob1 + i] = dz1;
  }
}

// Residual gradient: grad_theta (u''(x) - f(x)) approximated via finite
// differences of grad_theta u.
function ntkGradResidual(
  net: NtkNet,
  x: number,
  outGrad: Float64Array,
  scratch: Float64Array,
): void {
  const h = NTK_FD_H;
  ntkGradOut(net, x - h, scratch);
  for (let i = 0; i < outGrad.length; i++) outGrad[i] = scratch[i];
  ntkGradOut(net, x + h, scratch);
  for (let i = 0; i < outGrad.length; i++) outGrad[i] += scratch[i];
  ntkGradOut(net, x, scratch);
  for (let i = 0; i < outGrad.length; i++)
    outGrad[i] = (outGrad[i] - 2 * scratch[i]) / (h * h);
}

// Assemble an M x M symmetric Gram matrix from per-sample gradient vectors.
function gramFromGrads(grads: Float64Array[]): Float64Array {
  const M = grads.length;
  const K = new Float64Array(M * M);
  for (let i = 0; i < M; i++) {
    for (let j = i; j < M; j++) {
      let s = 0;
      const gi = grads[i];
      const gj = grads[j];
      for (let k = 0; k < gi.length; k++) s += gi[k] * gj[k];
      K[i * M + j] = s;
      K[j * M + i] = s;
    }
  }
  return K;
}

// Jacobi eigendecomposition for a small symmetric matrix. Returns sorted
// eigenvalues (descending). Size is M x M. Iterates until off-diagonal
// norm is below a tolerance or a step cap is reached.
function jacobiEigvalsDesc(K: Float64Array, M: number): number[] {
  // Copy K so the caller retains the original.
  const A = new Float64Array(K);
  const MAX_SWEEPS = 30;
  const TOL = 1e-10;
  for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
    let off = 0;
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < M; j++) {
        if (i === j) continue;
        off += A[i * M + j] * A[i * M + j];
      }
    }
    if (off < TOL) break;
    for (let p = 0; p < M - 1; p++) {
      for (let q = p + 1; q < M; q++) {
        const apq = A[p * M + q];
        if (Math.abs(apq) < 1e-14) continue;
        const app = A[p * M + p];
        const aqq = A[q * M + q];
        const theta = (aqq - app) / (2 * apq);
        const t =
          theta >= 0
            ? 1 / (theta + Math.sqrt(1 + theta * theta))
            : 1 / (theta - Math.sqrt(1 + theta * theta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        // Rotate rows p and q
        for (let k = 0; k < M; k++) {
          const akp = A[k * M + p];
          const akq = A[k * M + q];
          A[k * M + p] = c * akp - s * akq;
          A[k * M + q] = s * akp + c * akq;
        }
        // Rotate columns p and q
        for (let k = 0; k < M; k++) {
          const apk = A[p * M + k];
          const aqk = A[q * M + k];
          A[p * M + k] = c * apk - s * aqk;
          A[q * M + k] = s * apk + c * aqk;
        }
      }
    }
  }
  const eigs: number[] = [];
  for (let i = 0; i < M; i++) eigs.push(A[i * M + i]);
  eigs.sort((a, b) => b - a);
  return eigs;
}

// Ground truth source: u''(x) = f(x), solution sin(pi x).
function groundF(x: number): number {
  return -Math.PI * Math.PI * Math.sin(Math.PI * x);
}

type NtkHistory = { iter: number; dataEigs: number[]; pdeEigs: number[] };

export function NtkSpectrumLive() {
  const netRef = useRef<NtkNet | null>(null);
  const adamRef = useRef<{
    m: Float64Array;
    v: Float64Array;
    step: number;
  } | null>(null);
  const [iter, setIter] = useState(0);
  const [training, setTraining] = useState(true);
  const [ntkBalanced, setNtkBalanced] = useState(false);
  const [history, setHistory] = useState<NtkHistory[]>([]);
  const [dataCond, setDataCond] = useState(0);
  const [pdeCond, setPdeCond] = useState(0);
  const ntkBalancedRef = useRef(ntkBalanced);
  ntkBalancedRef.current = ntkBalanced;
  const historyRef = useRef<NtkHistory[]>([]);
  historyRef.current = history;
  const chartRef = useRef<HTMLCanvasElement | null>(null);
  const histRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const toggleFullscreen = useCallback(() => {
    if (!containerRef.current) return;
    if (document.fullscreenElement) {
      document.exitFullscreen();
    } else {
      containerRef.current.requestFullscreen();
    }
  }, []);

  useEffect(() => {
    const handler = () => setIsFullscreen(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", handler);
    return () => document.removeEventListener("fullscreenchange", handler);
  }, []);

  const reset = useCallback(() => {
    netRef.current = createNtkNet();
    const P = countNtkParams();
    adamRef.current = {
      m: new Float64Array(P),
      v: new Float64Array(P),
      step: 0,
    };
    setIter(0);
    setHistory([]);
  }, []);

  useEffect(() => {
    reset();
  }, [reset]);

  useEffect(() => {
    if (!training) return;
    const P = countNtkParams();
    const scratch = new Float64Array(P);
    const gradFlat = new Float64Array(P);
    const PER_TICK = 30;
    // Fixed sample points for NTK estimation
    const samples: number[] = [];
    for (let i = 0; i < NTK_M; i++) {
      samples.push(-0.9 + (1.8 * i) / (NTK_M - 1));
    }
    const dataGrads: Float64Array[] = Array.from({ length: NTK_M }, () => new Float64Array(P));
    const pdeGrads: Float64Array[] = Array.from({ length: NTK_M }, () => new Float64Array(P));
    const id = window.setInterval(() => {
      const net = netRef.current;
      const adam = adamRef.current;
      if (!net || !adam) return;
      for (let it = 0; it < PER_TICK; it++) {
        gradFlat.fill(0);
        // Data loss: Dirichlet BC at +-1 and supervised sin(pi x) at a few
        // points (solution target)
        const addGradSq = (x: number, target: number, weight: number) => {
          const gv = new Float64Array(P);
          ntkGradOut(net, x, gv);
          const out = ntkForward(net, x).out;
          const err = out - target;
          for (let p = 0; p < P; p++) gradFlat[p] += 2 * err * gv[p] * weight;
        };
        const w_data = 1;
        addGradSq(-1, 0, w_data);
        addGradSq(+1, 0, w_data);
        for (let s = 0; s < 3; s++) {
          const x = -0.8 + 1.6 * Math.random();
          addGradSq(x, Math.sin(Math.PI * x), w_data);
        }
        // PDE residual loss: (u''(x) - f(x))^2 with residual grad
        let w_pde = 1;
        if (ntkBalancedRef.current) {
          // Approximate NTK trace balancing: scale PDE loss by tr(K_uu)/tr(K_rr)
          // computed on the last cached diagonals (cheap but effective).
          // Uses a ref so the effect does not depend on `history` state.
          const latest = historyRef.current[historyRef.current.length - 1];
          if (latest) {
            const trU = latest.dataEigs.reduce((a, b) => a + b, 0);
            const trR = latest.pdeEigs.reduce((a, b) => a + b, 0);
            w_pde = trU / Math.max(trR, 1e-10);
          }
        }
        for (let s = 0; s < 8; s++) {
          const x = -0.95 + 1.9 * Math.random();
          const residGrad = new Float64Array(P);
          ntkGradResidual(net, x, residGrad, scratch);
          const h = NTK_FD_H;
          const uM = ntkForward(net, x - h).out;
          const uP = ntkForward(net, x + h).out;
          const u0 = ntkForward(net, x).out;
          const uxx = (uP - 2 * u0 + uM) / (h * h);
          const residual = uxx - groundF(x);
          for (let p = 0; p < P; p++) gradFlat[p] += 2 * residual * residGrad[p] * w_pde;
        }
        // Adam step
        adam.step++;
        const b1 = 0.9;
        const b2 = 0.999;
        const eps = 1e-8;
        const bc1 = 1 - Math.pow(b1, adam.step);
        const bc2 = 1 - Math.pow(b2, adam.step);
        const lr = 0.003;
        let off = 0;
        const apply = (arr: Float64Array) => {
          for (let i = 0; i < arr.length; i++) {
            const idx = off + i;
            adam.m[idx] = b1 * adam.m[idx] + (1 - b1) * gradFlat[idx];
            adam.v[idx] = b2 * adam.v[idx] + (1 - b2) * gradFlat[idx] * gradFlat[idx];
            const mhat = adam.m[idx] / bc1;
            const vhat = adam.v[idx] / bc2;
            arr[i] -= (lr * mhat) / (Math.sqrt(vhat) + eps);
          }
          off += arr.length;
        };
        apply(net.W1);
        apply(net.b1);
        apply(net.W2);
        apply(net.b2);
        apply(net.W3);
        apply(net.b3);
      }
      // After PER_TICK optimisation steps, recompute the NTKs on the fixed
      // sample points.
      for (let i = 0; i < NTK_M; i++) {
        ntkGradOut(net, samples[i], dataGrads[i]);
        ntkGradResidual(net, samples[i], pdeGrads[i], scratch);
      }
      const Kuu = gramFromGrads(dataGrads);
      const Krr = gramFromGrads(pdeGrads);
      const dataEigs = jacobiEigvalsDesc(Kuu, NTK_M);
      const pdeEigs = jacobiEigvalsDesc(Krr, NTK_M);
      const dataMax = Math.max(...dataEigs);
      const dataMin = dataEigs.filter((x) => x > 1e-14).reduce((a, b) => Math.min(a, b), dataMax);
      const pdeMax = Math.max(...pdeEigs);
      const pdeMin = pdeEigs.filter((x) => x > 1e-14).reduce((a, b) => Math.min(a, b), pdeMax);
      setDataCond(dataMax / Math.max(dataMin, 1e-14));
      setPdeCond(pdeMax / Math.max(pdeMin, 1e-14));
      setHistory((h) => {
        const next = h.concat([{ iter: (h.at(-1)?.iter ?? 0) + PER_TICK, dataEigs, pdeEigs }]);
        return next.length > 200 ? next.slice(-200) : next;
      });
      setIter((v) => v + PER_TICK);
    }, 80);
    return () => window.clearInterval(id);
  }, [training]);

  // Render spectrum chart: for the most recent eigenvalue set, plot data and
  // PDE eigenvalues on a shared log-vertical axis.
  useEffect(() => {
    const c = chartRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const W = c.width;
    const H = c.height;
    ctx.fillStyle = "#050509";
    ctx.fillRect(0, 0, W, H);
    if (history.length === 0) return;
    const last = history[history.length - 1];
    const all = last.dataEigs.concat(last.pdeEigs).filter((x) => x > 1e-14);
    if (all.length === 0) return;
    const lo = Math.log10(Math.min(...all));
    const hi = Math.log10(Math.max(...all));
    const span = Math.max(hi - lo, 0.6);
    // Gridlines
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 0.5;
    const nGrid = Math.min(8, Math.ceil(span) + 1);
    for (let g = 0; g <= nGrid; g++) {
      const y = 10 + ((H - 20) * g) / nGrid;
      ctx.beginPath();
      ctx.moveTo(42, y);
      ctx.lineTo(W - 8, y);
      ctx.stroke();
      const val = hi - (g / nGrid) * span;
      ctx.fillStyle = "#6b7280";
      ctx.font = "10px ui-monospace";
      ctx.fillText(`10^${val.toFixed(1)}`, 4, y + 3);
    }
    // Plot each eigenvalue as a horizontal stripe for data (blue) and PDE (amber)
    const plot = (eigs: number[], color: string, xOffset: number, label: string) => {
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.font = "10px ui-monospace";
      ctx.fillText(label, xOffset, 10);
      eigs.forEach((e) => {
        if (e <= 1e-14) return;
        const y = 10 + ((hi - Math.log10(e)) / span) * (H - 20);
        ctx.beginPath();
        ctx.moveTo(xOffset, y);
        ctx.lineTo(xOffset + 140, y);
        ctx.stroke();
      });
    };
    plot(last.dataEigs, "#60a5fa", (W - 42) / 2 - 100, "Data NTK (K_uu)");
    plot(last.pdeEigs, "#f59e0b", (W - 42) / 2 + 120, "PDE NTK (K_rr)");
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
    // Condition number badge
    ctx.fillStyle = "#9ca3af";
    ctx.font = "10px ui-monospace";
    ctx.fillText(
      `κ(K_uu) ≈ ${dataCond.toExponential(1)}    κ(K_rr) ≈ ${pdeCond.toExponential(1)}`,
      4,
      H - 6,
    );
  }, [history, dataCond, pdeCond]);

  // Trajectory of the largest eigenvalue of each kernel over training.
  useEffect(() => {
    const c = histRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const W = c.width;
    const H = c.height;
    ctx.fillStyle = "#050509";
    ctx.fillRect(0, 0, W, H);
    if (history.length < 2) return;
    const dataMax = history.map((h) => Math.max(...h.dataEigs));
    const pdeMax = history.map((h) => Math.max(...h.pdeEigs));
    const all = dataMax.concat(pdeMax).filter((x) => x > 1e-14);
    if (all.length === 0) return;
    const lo = Math.log10(Math.min(...all));
    const hi = Math.log10(Math.max(...all));
    const span = Math.max(hi - lo, 0.6);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 0.5;
    for (let g = 0; g <= 4; g++) {
      const y = 8 + ((H - 16) * g) / 4;
      ctx.beginPath();
      ctx.moveTo(36, y);
      ctx.lineTo(W - 4, y);
      ctx.stroke();
    }
    const drawSeries = (series: number[], color: string) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let k = 0; k < series.length; k++) {
        const x = 36 + (k / Math.max(1, series.length - 1)) * (W - 40);
        const l = Math.log10(Math.max(series[k], 1e-14));
        const y = 8 + ((hi - l) / span) * (H - 16);
        if (k === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawSeries(dataMax, "#60a5fa");
    drawSeries(pdeMax, "#f59e0b");
    ctx.fillStyle = "#6b7280";
    ctx.font = "10px ui-monospace";
    ctx.fillText("λ_max over iterations", 4, 14);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  }, [history]);

  return (
    <div
      ref={containerRef}
      className={
        "w-full border border-gray-800 bg-gray-950 p-3 sm:p-4 " +
        (isFullscreen ? "overflow-auto rounded-none" : "overflow-hidden rounded-xl")
      }
    >
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <div className="text-xs font-sans font-semibold text-gray-100">
            NTK spectrum: data loss vs. PDE residual
          </div>
          <div className="text-[10px] font-sans text-gray-500">
            Online eigendecomposition of{" "}
            <Tex tex="K_{uu}" /> and <Tex tex="K_{rr}" /> over a 10-point
            sample, updated every 30 training steps · SIREN 1→12→12→1,{" "}
            <Tex tex="\omega_0 = 30" />
          </div>
        </div>
        <div className="flex items-baseline gap-3 font-mono text-[10px] text-gray-500">
          <span>iter {iter}</span>
          <span className="text-gray-700">·</span>
          <button
            type="button"
            onClick={toggleFullscreen}
            className="rounded-md border border-gray-700 bg-gray-950 px-2.5 py-1 text-[11px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5 transition-colors"
          >
            {isFullscreen ? "\u22A0 exit" : "\u26F6 fullscreen"}
          </button>
          <a
            href="https://github.com/Robby955"
            target="_blank"
            rel="noopener noreferrer"
            className="underline decoration-gray-700 underline-offset-2 hover:text-gray-300"
          >
            @Robby955
          </a>
        </div>
      </div>
      <canvas
        ref={chartRef}
        width={640}
        height={260}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 260" }}
        className="rounded-md border border-gray-800"
      />
      <canvas
        ref={histRef}
        width={640}
        height={90}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 90" }}
        className="mt-2 rounded-md border border-gray-800"
      />
      <div className="mt-2 flex flex-wrap items-center gap-3 font-sans text-[11px] text-gray-400">
        <button
          type="button"
          onClick={() => setTraining((v) => !v)}
          className="rounded-md border border-gray-700 px-2 py-1 hover:border-amber-500/60"
        >
          {training ? "⏸ pause" : "▶ train"}
        </button>
        <button
          type="button"
          onClick={reset}
          className="rounded-md border border-gray-700 px-2 py-1 hover:border-amber-500/60"
        >
          ↺ reset
        </button>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={ntkBalanced}
            onChange={(e) => setNtkBalanced(e.target.checked)}
            className="h-3 w-3 accent-amber-500"
          />
          <span>
            NTK-balanced weighting{" "}
            <span className="text-gray-600">
              (Wang-Teng-Perdikaris 2021)
            </span>
          </span>
        </label>
      </div>
      <p className="mt-2 text-[11px] font-sans leading-snug text-gray-400">
        The data NTK <Tex tex="K_{uu}[i,j] = \langle\nabla_\theta u(x_i),\,\nabla_\theta u(x_j)\rangle" />{" "}
        has eigenvalues within roughly two decades (well-conditioned). The
        PDE-residual NTK{" "}
        <Tex tex="K_{rr}[i,j] = \langle\nabla_\theta r(x_i),\,\nabla_\theta r(x_j)\rangle" />,
        computed by finite-differencing <Tex tex="\nabla_\theta u" /> to get{" "}
        <Tex tex="\nabla_\theta u''" />, typically spreads across five to
        seven decades. This spectral gap is why the data loss converges while
        the PDE residual stalls (or vice versa). Toggle{" "}
        <em>NTK-balanced weighting</em> and the PDE loss is rescaled online
        by <Tex tex="\mathrm{tr}(K_{uu}) / \mathrm{tr}(K_{rr})" />; both
        spectra move toward the same band and training becomes balanced. This
        is the mechanism behind virtually every modern PINN training recipe.
      </p>
    </div>
  );
}
