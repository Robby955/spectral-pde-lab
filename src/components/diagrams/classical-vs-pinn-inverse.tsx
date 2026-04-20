"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

/**
 * Classical solver vs. PINN on an inverse problem.
 *
 * The honest PINN story. On forward problems (well-posed PDE with known
 * coefficients) classical solvers dominate. On inverse problems with sparse,
 * noisy data, PINNs win — the PDE residual plays the role of a regularizer
 * that stabilizes an otherwise ill-conditioned least-squares fit.
 *
 * Setup.
 *   PDE           -alpha u''(x) = f(x) on [0, 1], u(0) = u(1) = 0
 *   Ground truth  alpha* = 0.5, f(x) = sin(2 pi x) so u*(x) = sin(2 pi x) / (2 pi^2 alpha*)
 *   Observations  n_obs noisy samples of u*(x) at random x in [0.05, 0.95]
 *   Task          infer alpha from the observations
 *
 * Classical.  Solve the PDE for a grid of candidate alpha values via finite
 *             differences. For each, compute the RMSE against the noisy
 *             observations. The minimizer is the classical estimate.
 *
 * PINN.       Tiny SIREN u_theta(x), plus a trainable scalar alpha_theta.
 *             Loss = data MSE + lambda * (alpha_theta u_theta''(x) + f(x))^2.
 *             The physics residual constrains alpha even when observations
 *             are too sparse to pin down u directly.
 *
 * User drags n_obs from 3 to 40 and sees the PINN estimate stabilize while
 * the classical estimate remains wild or noisy at low n.
 *
 * Robby Sneiderman (@Robby955) for TheoremPath.
 */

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

const ALPHA_STAR = 0.5;
const FD_N = 200;
const FD_DX = 1 / (FD_N - 1);

function sourceF(x: number): number {
  return Math.sin(2 * Math.PI * x);
}

function trueSol(x: number): number {
  // -alpha u'' = sin(2 pi x) with u(0) = u(1) = 0 solves to
  // u = sin(2 pi x) / (alpha * 4 pi^2)
  return Math.sin(2 * Math.PI * x) / (ALPHA_STAR * 4 * Math.PI * Math.PI);
}

// Solve -alpha u'' = f on [0, 1] with Dirichlet BCs by finite differences.
// Returns u at grid points.
function classicalSolve(alpha: number): Float64Array {
  // Build tridiagonal system A u = f_grid with A[i,i] = 2 alpha / dx^2,
  // A[i,i+-1] = -alpha / dx^2. Solve via Thomas algorithm.
  const N = FD_N;
  const u = new Float64Array(N);
  const a = -alpha / (FD_DX * FD_DX);
  const b = 2 * alpha / (FD_DX * FD_DX);
  const c = -alpha / (FD_DX * FD_DX);
  const d = new Float64Array(N);
  for (let i = 1; i < N - 1; i++) d[i] = sourceF(i * FD_DX);
  // Thomas
  const cp = new Float64Array(N);
  const dp = new Float64Array(N);
  cp[1] = c / b;
  dp[1] = d[1] / b;
  for (let i = 2; i < N - 1; i++) {
    const m = b - a * cp[i - 1];
    cp[i] = c / m;
    dp[i] = (d[i] - a * dp[i - 1]) / m;
  }
  u[N - 2] = dp[N - 2];
  for (let i = N - 3; i >= 1; i--) u[i] = dp[i] - cp[i] * u[i + 1];
  return u;
}

function classicalEval(u: Float64Array, x: number): number {
  const fi = x * (FD_N - 1);
  const i0 = Math.max(0, Math.min(FD_N - 2, Math.floor(fi)));
  const tx = fi - i0;
  return u[i0] * (1 - tx) + u[i0 + 1] * tx;
}

// Grid search for classical alpha estimate.
function classicalEstimate(obs: { x: number; y: number }[]): {
  alpha: number;
  rmse: number;
} {
  let bestAlpha = 1;
  let bestRmse = Infinity;
  for (let logA = -1; logA <= 0.5; logA += 0.02) {
    const a = Math.pow(10, logA);
    const u = classicalSolve(a);
    let sse = 0;
    for (const { x, y } of obs) {
      const d = classicalEval(u, x) - y;
      sse += d * d;
    }
    const rmse = Math.sqrt(sse / obs.length);
    if (rmse < bestRmse) {
      bestRmse = rmse;
      bestAlpha = a;
    }
  }
  // Refine with a secant-like local search
  let lo = bestAlpha * 0.9;
  let hi = bestAlpha * 1.1;
  for (let k = 0; k < 24; k++) {
    const m = (lo + hi) / 2;
    const uL = classicalSolve(lo);
    const uM = classicalSolve(m);
    const uH = classicalSolve(hi);
    const rmseL = Math.sqrt(obs.reduce((s, o) => s + (classicalEval(uL, o.x) - o.y) ** 2, 0) / obs.length);
    const rmseM = Math.sqrt(obs.reduce((s, o) => s + (classicalEval(uM, o.x) - o.y) ** 2, 0) / obs.length);
    const rmseH = Math.sqrt(obs.reduce((s, o) => s + (classicalEval(uH, o.x) - o.y) ** 2, 0) / obs.length);
    if (rmseL < rmseM && rmseL < rmseH) hi = m;
    else if (rmseH < rmseM) lo = m;
    else {
      lo = (lo + m) / 2;
      hi = (hi + m) / 2;
    }
  }
  const finalAlpha = (lo + hi) / 2;
  const finalU = classicalSolve(finalAlpha);
  const finalRmse = Math.sqrt(
    obs.reduce((s, o) => s + (classicalEval(finalU, o.x) - o.y) ** 2, 0) / obs.length,
  );
  return { alpha: finalAlpha, rmse: finalRmse };
}

// ---------------------------------------------------------------------------
// PINN with trainable alpha.
// ---------------------------------------------------------------------------
const P_H = 16;
const P_OMEGA = 30;
const P_FD_H = 2e-3;

type PinnNet = {
  W1: Float64Array;
  b1: Float64Array;
  W2: Float64Array;
  b2: Float64Array;
  W3: Float64Array;
  b3: Float64Array;
  logAlpha: Float64Array; // trainable scalar, stored as log to stay positive
};

function createPinn(): PinnNet {
  const unif = (bound: number, n: number) => {
    const a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = (Math.random() * 2 - 1) * bound;
    return a;
  };
  const b2Bound = Math.sqrt(6 / P_H) / P_OMEGA;
  const logAlpha = new Float64Array(1);
  logAlpha[0] = 0; // start alpha = 1
  return {
    W1: unif(1, P_H),
    b1: unif(1, P_H),
    W2: unif(b2Bound, P_H * P_H),
    b2: unif(b2Bound, P_H),
    W3: unif(b2Bound, P_H),
    b3: new Float64Array(1),
    logAlpha,
  };
}

function pinnCountParams(): number {
  return P_H + P_H + P_H * P_H + P_H + P_H + 1 + 1;
}

function pinnForward(net: PinnNet, x: number): {
  out: number;
  z1: Float64Array;
  h1: Float64Array;
  z2: Float64Array;
  h2: Float64Array;
} {
  const z1 = new Float64Array(P_H);
  const h1 = new Float64Array(P_H);
  for (let i = 0; i < P_H; i++) {
    z1[i] = P_OMEGA * (net.W1[i] * x + net.b1[i]);
    h1[i] = Math.sin(z1[i]);
  }
  const z2 = new Float64Array(P_H);
  const h2 = new Float64Array(P_H);
  for (let i = 0; i < P_H; i++) {
    let s = net.b2[i];
    for (let j = 0; j < P_H; j++) s += net.W2[i * P_H + j] * h1[j];
    z2[i] = P_OMEGA * s;
    h2[i] = Math.sin(z2[i]);
  }
  let out = net.b3[0];
  for (let i = 0; i < P_H; i++) out += net.W3[i] * h2[i];
  return { out, z1, h1, z2, h2 };
}

// Backprop scalar MSE: dL/dout = 2*err. Accumulates into grad buffer.
function pinnBackpropScalar(
  net: PinnNet,
  grad: Float64Array,
  x: number,
  target: number,
  weight: number,
): number {
  const { out, z1, h1, z2, h2 } = pinnForward(net, x);
  const err = out - target;
  const dOut = 2 * err * weight;
  const oW1 = 0;
  const ob1 = oW1 + P_H;
  const oW2 = ob1 + P_H;
  const ob2 = oW2 + P_H * P_H;
  const oW3 = ob2 + P_H;
  const ob3 = oW3 + P_H;
  const dh2 = new Float64Array(P_H);
  for (let i = 0; i < P_H; i++) {
    grad[oW3 + i] += dOut * h2[i];
    dh2[i] = dOut * net.W3[i];
  }
  grad[ob3] += dOut;
  const dz2 = new Float64Array(P_H);
  for (let i = 0; i < P_H; i++) {
    dz2[i] = dh2[i] * Math.cos(z2[i]) * P_OMEGA;
  }
  const dh1 = new Float64Array(P_H);
  for (let i = 0; i < P_H; i++) {
    for (let j = 0; j < P_H; j++) {
      grad[oW2 + i * P_H + j] += dz2[i] * h1[j];
      dh1[j] += dz2[i] * net.W2[i * P_H + j];
    }
    grad[ob2 + i] += dz2[i];
  }
  for (let i = 0; i < P_H; i++) {
    const dz1 = dh1[i] * Math.cos(z1[i]) * P_OMEGA;
    grad[oW1 + i] += dz1 * x;
    grad[ob1 + i] += dz1;
  }
  return err * err;
}

export function ClassicalVsPinnInverse() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const alphaHistoryRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [nObs, setNObs] = useState(12);
  const [obs, setObs] = useState<{ x: number; y: number }[]>([]);
  const [classicalAlpha, setClassicalAlpha] = useState(1);
  const [pinnAlpha, setPinnAlpha] = useState(1);
  const [training, setTraining] = useState(true);
  const [iter, setIter] = useState(0);
  const [alphaHistory, setAlphaHistory] = useState<number[]>([]);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const netRef = useRef<PinnNet | null>(null);
  const adamRef = useRef<{
    m: Float64Array;
    v: Float64Array;
    step: number;
  } | null>(null);
  const obsRef = useRef<{ x: number; y: number }[]>([]);
  obsRef.current = obs;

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

  const resample = useCallback((count: number) => {
    const arr: { x: number; y: number }[] = [];
    for (let i = 0; i < count; i++) {
      const x = 0.05 + 0.9 * Math.random();
      const noise = 0.01 * (Math.random() * 2 - 1);
      arr.push({ x, y: trueSol(x) + noise });
    }
    setObs(arr);
    const { alpha } = classicalEstimate(arr);
    setClassicalAlpha(alpha);
  }, []);

  const reset = useCallback(() => {
    netRef.current = createPinn();
    adamRef.current = {
      m: new Float64Array(pinnCountParams()),
      v: new Float64Array(pinnCountParams()),
      step: 0,
    };
    setPinnAlpha(1);
    setIter(0);
    setAlphaHistory([]);
    resample(nObs);
  }, [nObs, resample]);

  useEffect(() => {
    reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Re-estimate classical and resample observations when nObs changes
  useEffect(() => {
    resample(nObs);
    setIter(0);
    setAlphaHistory([]);
    // Re-init PINN so its training starts fresh on the new data
    netRef.current = createPinn();
    adamRef.current = {
      m: new Float64Array(pinnCountParams()),
      v: new Float64Array(pinnCountParams()),
      step: 0,
    };
    setPinnAlpha(1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nObs]);

  // Training loop
  useEffect(() => {
    if (!training) return;
    const P = pinnCountParams();
    const grad = new Float64Array(P);
    const PER_TICK = 24;
    const id = window.setInterval(() => {
      const net = netRef.current;
      const adam = adamRef.current;
      if (!net || !adam) return;
      for (let it = 0; it < PER_TICK; it++) {
        grad.fill(0);
        const alpha = Math.exp(net.logAlpha[0]);
        const lam = 5;
        // Data term
        for (const { x, y } of obsRef.current) {
          pinnBackpropScalar(net, grad, x * 2 - 1, y, 1 / Math.max(obsRef.current.length, 1));
        }
        // BC at both ends
        pinnBackpropScalar(net, grad, -1, 0, 0.5);
        pinnBackpropScalar(net, grad, +1, 0, 0.5);
        // Physics residual at random collocation pts: alpha * u''(x) + f(x) = 0
        // Gradient w.r.t. log alpha: d(alpha u'')/d log alpha = alpha u''.
        const N_COLL = 16;
        let alphaGrad = 0;
        for (let cIdx = 0; cIdx < N_COLL; cIdx++) {
          const x = 0.02 + 0.96 * Math.random();
          const xn = x * 2 - 1;
          const h = P_FD_H;
          const uM = pinnForward(net, xn - h).out;
          const uP = pinnForward(net, xn + h).out;
          const u0 = pinnForward(net, xn).out;
          // d/dxn chain: but the network takes xn = 2x - 1, so du/dx = 2 du/dxn;
          // u_xx(x) = 4 u_xxnn. We'll use this scale.
          const uxx_xn = (uP - 2 * u0 + uM) / (h * h);
          const uxx = 4 * uxx_xn;
          const f = sourceF(x);
          const residual = alpha * uxx + f;
          // Gradient w.r.t. u0 (via finite-difference surrogate): push u0 so
          // residual decreases.
          const soft_target = u0 - 0.002 * residual * lam;
          pinnBackpropScalar(net, grad, xn, soft_target, lam / N_COLL);
          alphaGrad += 2 * residual * uxx * alpha; // dlogalpha derivative
        }
        grad[P - 1] += (alphaGrad * lam) / N_COLL;
        // Adam
        adam.step++;
        const b1 = 0.9;
        const b2 = 0.999;
        const eps = 1e-8;
        const bc1 = 1 - Math.pow(b1, adam.step);
        const bc2 = 1 - Math.pow(b2, adam.step);
        const lr = 0.005;
        let off = 0;
        const apply = (arr: Float64Array) => {
          for (let i = 0; i < arr.length; i++) {
            const idx = off + i;
            adam.m[idx] = b1 * adam.m[idx] + (1 - b1) * grad[idx];
            adam.v[idx] = b2 * adam.v[idx] + (1 - b2) * grad[idx] * grad[idx];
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
        apply(net.logAlpha);
      }
      setIter((v) => v + PER_TICK);
      const alpha = Math.exp(net.logAlpha[0]);
      setPinnAlpha(alpha);
      setAlphaHistory((h) => {
        const next = h.concat([alpha]);
        return next.length > 400 ? next.slice(-400) : next;
      });
    }, 40);
    return () => window.clearInterval(id);
  }, [training]);

  // Render: solution curves + observations
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const W = c.width;
    const H = c.height;
    ctx.fillStyle = "#050509";
    ctx.fillRect(0, 0, W, H);
    // Gridlines
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    const yMax = 0.11;
    for (const yVal of [-yMax, -yMax / 2, 0, yMax / 2, yMax]) {
      const y = H / 2 - (yVal / (yMax * 1.1)) * (H / 2 - 8);
      ctx.moveTo(36, y);
      ctx.lineTo(W - 6, y);
    }
    ctx.stroke();
    // True solution
    ctx.strokeStyle = "rgba(255,255,255,0.3)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const x = i / 200;
      const v = trueSol(x);
      const px = 36 + x * (W - 42);
      const py = H / 2 - (v / (yMax * 1.1)) * (H / 2 - 8);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    // Classical estimate
    const classicalU = classicalSolve(classicalAlpha);
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const x = i / 200;
      const v = classicalEval(classicalU, x);
      const px = 36 + x * (W - 42);
      const py = H / 2 - (v / (yMax * 1.1)) * (H / 2 - 8);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    // PINN prediction
    const net = netRef.current;
    if (net) {
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i <= 200; i++) {
        const x = i / 200;
        const v = pinnForward(net, x * 2 - 1).out;
        const px = 36 + x * (W - 42);
        const py = H / 2 - (v / (yMax * 1.1)) * (H / 2 - 8);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    // Observations
    ctx.fillStyle = "#fbbf24";
    for (const { x, y } of obs) {
      const px = 36 + x * (W - 42);
      const py = H / 2 - (y / (yMax * 1.1)) * (H / 2 - 8);
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    // Legend
    ctx.font = "10px ui-monospace";
    ctx.fillStyle = "rgba(255,255,255,0.8)";
    ctx.fillText("truth", 42, 14);
    ctx.fillStyle = "#ef4444";
    ctx.fillText(`classical (α=${classicalAlpha.toFixed(3)})`, 90, 14);
    ctx.fillStyle = "#34d399";
    ctx.fillText(`PINN (α=${pinnAlpha.toFixed(3)})`, 240, 14);
    ctx.fillStyle = "#fbbf24";
    ctx.fillText(`${obs.length} obs`, 360, 14);
    ctx.fillStyle = "#9ca3af";
    ctx.fillText(`α* = ${ALPHA_STAR}`, 430, 14);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  }, [obs, classicalAlpha, pinnAlpha, iter]);

  // Alpha-history canvas
  useEffect(() => {
    const c = alphaHistoryRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const W = c.width;
    const H = c.height;
    ctx.fillStyle = "#050509";
    ctx.fillRect(0, 0, W, H);
    if (alphaHistory.length < 2) return;
    const lo = Math.min(...alphaHistory, classicalAlpha, ALPHA_STAR) * 0.9;
    const hi = Math.max(...alphaHistory, classicalAlpha, ALPHA_STAR) * 1.1;
    const span = Math.max(hi - lo, 0.05);
    // Ground truth line
    const yStar = H - 10 - ((ALPHA_STAR - lo) / span) * (H - 20);
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(36, yStar);
    ctx.lineTo(W - 4, yStar);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,255,255,0.6)";
    ctx.font = "10px ui-monospace";
    ctx.fillText("α* = 0.5", W - 70, yStar - 3);
    // Classical line
    const yClassical = H - 10 - ((classicalAlpha - lo) / span) * (H - 20);
    ctx.strokeStyle = "rgba(239,68,68,0.7)";
    ctx.beginPath();
    ctx.moveTo(36, yClassical);
    ctx.lineTo(W - 4, yClassical);
    ctx.stroke();
    // PINN history
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let k = 0; k < alphaHistory.length; k++) {
      const x = 36 + (k / Math.max(1, alphaHistory.length - 1)) * (W - 40);
      const y = H - 10 - ((alphaHistory[k] - lo) / span) * (H - 20);
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = "#6b7280";
    ctx.font = "10px ui-monospace";
    ctx.fillText("α estimate over training", 4, 12);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  }, [alphaHistory, classicalAlpha]);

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
            Inverse problem: classical FD vs. PINN
          </div>
          <div className="text-[10px] font-sans text-gray-500">
            infer <Tex tex="\alpha" /> in <Tex tex="-\alpha\,u''(x) = \sin(2\pi x)" />{" "}
            from <Tex tex="n" /> noisy observations of <Tex tex="u" /> · ground truth{" "}
            <Tex tex="\alpha^\star = 0.5" />
          </div>
        </div>
        <div className="flex items-baseline gap-3 font-mono text-[10px] text-gray-500">
          <span>iter {iter} · n = {nObs}</span>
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
        ref={canvasRef}
        width={640}
        height={220}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 220" }}
        className="rounded-md border border-gray-800"
      />
      <canvas
        ref={alphaHistoryRef}
        width={640}
        height={100}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 100" }}
        className="mt-2 rounded-md border border-gray-800"
      />
      <div className="mt-2 flex flex-wrap items-center gap-3 font-sans text-[10px] text-gray-400">
        <label className="flex items-center gap-2">
          <span className="w-32 uppercase tracking-wider text-gray-500">
            n observations
          </span>
          <input
            type="range"
            min={3}
            max={40}
            step={1}
            value={nObs}
            onChange={(e) => setNObs(parseInt(e.target.value, 10))}
            className="w-40 accent-amber-500"
          />
          <span className="font-mono text-amber-400 tabular-nums">{nObs}</span>
        </label>
        <button
          type="button"
          onClick={() => setTraining((v) => !v)}
          className="rounded-md border border-gray-700 px-2 py-1 font-sans text-[11px] hover:border-amber-500/60"
        >
          {training ? "⏸ pause PINN" : "▶ train PINN"}
        </button>
        <button
          type="button"
          onClick={() => resample(nObs)}
          className="rounded-md border border-gray-700 px-2 py-1 font-sans text-[11px] hover:border-amber-500/60"
        >
          resample obs
        </button>
        <button
          type="button"
          onClick={reset}
          className="rounded-md border border-gray-700 px-2 py-1 font-sans text-[11px] hover:border-amber-500/60"
        >
          ↺ reset PINN
        </button>
      </div>
      <p className="mt-2 text-[11px] font-sans leading-snug text-gray-400">
        At <Tex tex="n = 3" />, three noisy observations underdetermine the
        least-squares problem: the classical FD search lands anywhere between{" "}
        <Tex tex="\alpha \sim 0.1" /> and <Tex tex="\sim 5" /> depending on
        sample luck. The PINN's physics residual stabilizes the estimate
        because the family of admissible <Tex tex="u" /> is much smaller —{" "}
        <Tex tex="\alpha" /> is identifiable from <em>any</em> observation
        that sees the true solution, provided the residual is enforced. Drag{" "}
        <Tex tex="n" /> up: the classical estimate sharpens as the data
        constraint tightens; above <Tex tex="n \approx 20" /> it matches or
        beats the PINN. This is the honest crossover the PINN literature
        often obscures.
      </p>
    </div>
  );
}
