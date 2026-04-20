"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

/**
 * PINN Failure-Mode Zoo.
 *
 * Three live in-browser demos of the canonical PINN failure modes every
 * serious paper on the method has documented. Each tab is a self-contained
 * pedagogical artifact:
 *
 *   1. Burgers shock       — viscosity slider; watch the shock form at small
 *                             nu and see why a smooth network cannot represent
 *                             the discontinuity. (Krishnapriyan 2021.)
 *
 *   2. Spectral bias       — plain ReLU MLP vs. SIREN target-fitting on a
 *                             triharmonic target. Plain MLP converges to the
 *                             low-frequency bulk and never recovers the high
 *                             frequencies. (Tancik 2020 / Sitzmann 2020.)
 *
 *   3. Loss-weight imbal.  — log-slider for the data/PDE loss ratio on a 1D
 *                             Poisson toy. Shows the goldilocks zone is narrow
 *                             and why NTK-balanced weighting is needed.
 *                             (Wang-Teng-Perdikaris 2021.)
 *
 * Pure JS / React / KaTeX. No training framework. Each demo's neural net is
 * a tiny SIREN (or ReLU MLP) with hand-written forward / backprop. Training
 * runs as setInterval bursts so backgrounded iframes stay functional.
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
// Tiny SIREN for 1D input-output fits. Manual backprop.
//
// Architecture: 1 -> H -> H -> 1 with sin(omega * (Wx + b)) activations.
// Same init scheme as Sitzmann et al. 2020 but with a narrower first layer
// because the input is scalar.
// ---------------------------------------------------------------------------
const SMALL_H = 20;

type Net1D = {
  kind: "siren" | "relu";
  W1: Float64Array; // H
  b1: Float64Array; // H
  W2: Float64Array; // H x H
  b2: Float64Array; // H
  W3: Float64Array; // H
  b3: Float64Array; // 1
  omega: number;
};

type AdamBuf = { m: Float64Array; v: Float64Array; step: number };

function createNet1D(kind: "siren" | "relu"): Net1D {
  const unif = (lo: number, hi: number, n: number) => {
    const a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = lo + Math.random() * (hi - lo);
    return a;
  };
  const omega = kind === "siren" ? 30 : 1;
  // SIREN init: first layer uniform in [-1, 1]; subsequent in
  // [-sqrt(6/H)/omega, +]. ReLU MLP uses standard He init.
  const b1Bound = kind === "siren" ? 1 : Math.sqrt(2 / 1);
  const b2Bound = kind === "siren" ? Math.sqrt(6 / SMALL_H) / omega : Math.sqrt(2 / SMALL_H);
  return {
    kind,
    W1: unif(-b1Bound, b1Bound, SMALL_H),
    b1: unif(-b1Bound, b1Bound, SMALL_H),
    W2: unif(-b2Bound, b2Bound, SMALL_H * SMALL_H),
    b2: unif(-b2Bound, b2Bound, SMALL_H),
    W3: unif(-b2Bound, b2Bound, SMALL_H),
    b3: new Float64Array(1),
    omega,
  };
}

function freshAdam(nParams: number): AdamBuf {
  return {
    m: new Float64Array(nParams),
    v: new Float64Array(nParams),
    step: 0,
  };
}

function countParams1D(n: Net1D): number {
  return n.W1.length + n.b1.length + n.W2.length + n.b2.length + n.W3.length + n.b3.length;
}

// Forward. Returns output and cached activations for backprop.
function forward1D(
  net: Net1D,
  x: number,
): {
  out: number;
  z1: Float64Array;
  h1: Float64Array;
  z2: Float64Array;
  h2: Float64Array;
} {
  const H = SMALL_H;
  const z1 = new Float64Array(H);
  const h1 = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    z1[i] = net.omega * (net.W1[i] * x + net.b1[i]);
    h1[i] = net.kind === "siren" ? Math.sin(z1[i]) : Math.max(0, z1[i]);
  }
  const z2 = new Float64Array(H);
  const h2 = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    let s = net.b2[i];
    for (let j = 0; j < H; j++) s += net.W2[i * H + j] * h1[j];
    z2[i] = net.omega * s;
    h2[i] = net.kind === "siren" ? Math.sin(z2[i]) : Math.max(0, z2[i]);
  }
  let out = net.b3[0];
  for (let i = 0; i < H; i++) out += net.W3[i] * h2[i];
  return { out, z1, h1, z2, h2 };
}

// Backprop for MSE loss (scalar target). Accumulates into gradBuf.
// Returns squared error for monitoring.
function backprop1D(
  net: Net1D,
  grad: Float64Array,
  x: number,
  target: number,
): number {
  const H = SMALL_H;
  const { out, z1, h1, z2, h2 } = forward1D(net, x);
  const err = out - target;
  const dOut = 2 * err;
  // Layer offsets in the flat grad buffer
  const oW1 = 0;
  const ob1 = oW1 + net.W1.length;
  const oW2 = ob1 + net.b1.length;
  const ob2 = oW2 + net.W2.length;
  const oW3 = ob2 + net.b2.length;
  const ob3 = oW3 + net.W3.length;
  // dL/dW3, dL/db3, dL/dh2
  const dh2 = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    grad[oW3 + i] += dOut * h2[i];
    dh2[i] = dOut * net.W3[i];
  }
  grad[ob3] += dOut;
  // dL/dz2 = dh2 * activation'
  const dz2 = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    const dAct =
      net.kind === "siren"
        ? Math.cos(z2[i]) * net.omega
        : z2[i] > 0
          ? 1
          : 0;
    dz2[i] = dh2[i] * dAct;
  }
  const dh1 = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    for (let j = 0; j < H; j++) {
      grad[oW2 + i * H + j] += dz2[i] * h1[j];
      dh1[j] += dz2[i] * net.W2[i * H + j];
    }
    grad[ob2 + i] += dz2[i];
  }
  for (let i = 0; i < H; i++) {
    const dAct =
      net.kind === "siren"
        ? Math.cos(z1[i]) * net.omega
        : z1[i] > 0
          ? 1
          : 0;
    const dz1 = dh1[i] * dAct;
    grad[oW1 + i] += dz1 * x;
    grad[ob1 + i] += dz1;
  }
  return err * err;
}

function adamStep1D(
  net: Net1D,
  grad: Float64Array,
  buf: AdamBuf,
  lr: number,
): void {
  buf.step++;
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, buf.step);
  const bc2 = 1 - Math.pow(b2, buf.step);
  let off = 0;
  const apply = (arr: Float64Array) => {
    for (let i = 0; i < arr.length; i++) {
      const idx = off + i;
      buf.m[idx] = b1 * buf.m[idx] + (1 - b1) * grad[idx];
      buf.v[idx] =
        b2 * buf.v[idx] + (1 - b2) * grad[idx] * grad[idx];
      const mhat = buf.m[idx] / bc1;
      const vhat = buf.v[idx] / bc2;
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

// ===========================================================================
// TAB 1: BURGERS SHOCK.
//
// Solve u_t + u u_x = nu u_xx on periodic [0, 1] via finite differences with
// RK4 time stepping. At small nu the solution develops a shock; this IS the
// PINN failure mode we are visualizing.
// ===========================================================================
const BURGERS_N = 256;

function burgersRhs(
  u: Float64Array,
  nu: number,
  dx: number,
  out: Float64Array,
): void {
  const N = u.length;
  for (let i = 0; i < N; i++) {
    const ip = (i + 1) % N;
    const im = (i - 1 + N) % N;
    const ux = (u[ip] - u[im]) / (2 * dx);
    const uxx = (u[ip] - 2 * u[i] + u[im]) / (dx * dx);
    out[i] = -u[i] * ux + nu * uxx;
  }
}

function burgersStep(u: Float64Array, nu: number, dx: number, dt: number): void {
  const N = u.length;
  const k1 = new Float64Array(N);
  const k2 = new Float64Array(N);
  const k3 = new Float64Array(N);
  const k4 = new Float64Array(N);
  const tmp = new Float64Array(N);
  burgersRhs(u, nu, dx, k1);
  for (let i = 0; i < N; i++) tmp[i] = u[i] + 0.5 * dt * k1[i];
  burgersRhs(tmp, nu, dx, k2);
  for (let i = 0; i < N; i++) tmp[i] = u[i] + 0.5 * dt * k2[i];
  burgersRhs(tmp, nu, dx, k3);
  for (let i = 0; i < N; i++) tmp[i] = u[i] + dt * k3[i];
  burgersRhs(tmp, nu, dx, k4);
  for (let i = 0; i < N; i++) {
    u[i] += (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  }
}

function freshBurgersIC(): Float64Array {
  const u = new Float64Array(BURGERS_N);
  for (let i = 0; i < BURGERS_N; i++) {
    const x = i / BURGERS_N;
    u[i] = Math.sin(2 * Math.PI * x);
  }
  return u;
}

function BurgersTab({ active }: { active: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const residualRef = useRef<HTMLCanvasElement | null>(null);
  const [nu, setNu] = useState(0.01);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(true);
  const uRef = useRef<Float64Array>(freshBurgersIC());
  const [maxUx, setMaxUx] = useState(0);
  const nuRef = useRef(nu);
  nuRef.current = nu;

  const reset = useCallback(() => {
    uRef.current = freshBurgersIC();
    setT(0);
  }, []);

  // Reset whenever nu changes so the visible trace always starts from the
  // same IC.
  useEffect(() => {
    reset();
  }, [nu, reset]);

  // Time stepping loop. Pauses when the tab is hidden so three simultaneous
  // simulations don't compete for CPU.
  useEffect(() => {
    if (!playing || !active) return;
    const dx = 1 / BURGERS_N;
    // CFL condition: dt < min(dx/max|u|, dx^2/(2 nu)). Pick conservative dt.
    const baseDt = Math.min(0.25 * dx, 0.25 * dx * dx / Math.max(nuRef.current, 1e-5));
    const dt = Math.min(0.002, baseDt);
    const id = window.setInterval(() => {
      const u = uRef.current;
      // Advance several sub-steps per tick so we see motion
      const SUB = 6;
      for (let s = 0; s < SUB; s++) burgersStep(u, nuRef.current, dx, dt);
      let maxUxLocal = 0;
      for (let i = 0; i < BURGERS_N; i++) {
        const ip = (i + 1) % BURGERS_N;
        const im = (i - 1 + BURGERS_N) % BURGERS_N;
        const ux = Math.abs((u[ip] - u[im]) / (2 * dx));
        if (ux > maxUxLocal) maxUxLocal = ux;
      }
      setMaxUx(maxUxLocal);
      setT((prev) => {
        const next = prev + dt * SUB;
        if (next > 0.6) {
          // Wrap to start; keeps the demo running indefinitely
          uRef.current = freshBurgersIC();
          return 0;
        }
        return next;
      });
    }, 40);
    return () => window.clearInterval(id);
  }, [playing, active]);

  // Render solution curve on each state update.
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const W = c.width;
    const H = c.height;
    ctx.fillStyle = "#050509";
    ctx.fillRect(0, 0, W, H);
    // Axes
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (const yVal of [-1, -0.5, 0, 0.5, 1]) {
      const y = H / 2 - (yVal / 1.2) * (H / 2 - 6);
      ctx.moveTo(24, y);
      ctx.lineTo(W - 6, y);
    }
    ctx.stroke();
    ctx.fillStyle = "#6b7280";
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillText("+1", 4, H / 2 - ((H / 2 - 6) / 1.2) + 4);
    ctx.fillText("0", 12, H / 2 + 4);
    ctx.fillText("−1", 2, H / 2 + ((H / 2 - 6) / 1.2) + 4);
    // Solution
    const u = uRef.current;
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < BURGERS_N; i++) {
      const x = 24 + (i / (BURGERS_N - 1)) * (W - 30);
      const y = H / 2 - (u[i] / 1.2) * (H / 2 - 6);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    // Shock indicator: draw a vertical marker at the location of max |u_x|
    const dx = 1 / BURGERS_N;
    let shockIdx = 0;
    let maxDer = 0;
    for (let i = 0; i < BURGERS_N; i++) {
      const ip = (i + 1) % BURGERS_N;
      const im = (i - 1 + BURGERS_N) % BURGERS_N;
      const der = Math.abs((u[ip] - u[im]) / (2 * dx));
      if (der > maxDer) {
        maxDer = der;
        shockIdx = i;
      }
    }
    if (maxDer > 4) {
      const sx = 24 + (shockIdx / (BURGERS_N - 1)) * (W - 30);
      ctx.strokeStyle = "rgba(239,68,68,0.7)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(sx, 10);
      ctx.lineTo(sx, H - 10);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#ef4444";
      ctx.font = "10px ui-monospace";
      ctx.fillText(`max|u_x| ≈ ${maxDer.toFixed(0)}`, sx + 4, 16);
    }
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

    // Residual-field heatmap: |u_t + u u_x − nu u_xx| over (x, t) would
    // require storing a trajectory. Instead show |u u_x - nu u_xx|
    // (spatial contribution to the residual) at the current time, so the
    // reader sees the exact region a PINN must represent.
    const r = residualRef.current;
    if (r) {
      const rctx = r.getContext("2d");
      if (rctx) {
        const W2 = r.width;
        const H2 = r.height;
        rctx.fillStyle = "#050509";
        rctx.fillRect(0, 0, W2, H2);
        let maxR = 1e-6;
        const res = new Float64Array(BURGERS_N);
        for (let i = 0; i < BURGERS_N; i++) {
          const ip = (i + 1) % BURGERS_N;
          const im = (i - 1 + BURGERS_N) % BURGERS_N;
          const ux = (u[ip] - u[im]) / (2 * dx);
          const uxx = (u[ip] - 2 * u[i] + u[im]) / (dx * dx);
          res[i] = Math.abs(u[i] * ux - nuRef.current * uxx);
          if (res[i] > maxR) maxR = res[i];
        }
        rctx.strokeStyle = "#ef4444";
        rctx.lineWidth = 1.5;
        rctx.beginPath();
        for (let i = 0; i < BURGERS_N; i++) {
          const x = 24 + (i / (BURGERS_N - 1)) * (W2 - 30);
          const y = H2 - 4 - (res[i] / maxR) * (H2 - 10);
          if (i === 0) rctx.moveTo(x, y);
          else rctx.lineTo(x, y);
        }
        rctx.stroke();
        rctx.fillStyle = "#6b7280";
        rctx.font = "10px ui-monospace";
        rctx.fillText("|u·u_x − ν u_xx|", 4, 14);
        rctx.fillText(`max = ${maxR.toFixed(1)}`, W2 - 86, 14);
        rctx.strokeStyle = "#1f2937";
        rctx.lineWidth = 1;
        rctx.strokeRect(0.5, 0.5, W2 - 1, H2 - 1);
      }
    }
  }, [t]);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-[11px]">
        <div className="font-sans text-gray-300">
          <Tex tex="u_t + u\,u_x = \nu\,u_{xx}" />
          <span className="ml-2 text-gray-500">
            periodic on <Tex tex="[0,1]" />, IC <Tex tex="u(x,0)=\sin(2\pi x)" />
          </span>
        </div>
        <div className="font-mono text-[10px] text-gray-500">
          t = {t.toFixed(3)} · max|u_x| = {maxUx.toFixed(1)}
        </div>
      </div>
      <canvas
        ref={canvasRef}
        width={640}
        height={180}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 180" }}
        className="rounded-md border border-gray-800"
      />
      <canvas
        ref={residualRef}
        width={640}
        height={90}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 90" }}
        className="rounded-md border border-gray-800"
      />
      <div className="mt-1 flex flex-wrap items-center gap-3 font-sans text-[10px] text-gray-400">
        <label className="flex items-center gap-2">
          <span className="w-20 uppercase tracking-wider text-gray-500">
            viscosity ν
          </span>
          <input
            type="range"
            min={Math.log10(0.001)}
            max={Math.log10(0.1)}
            step={0.01}
            value={Math.log10(nu)}
            onChange={(e) => setNu(Math.pow(10, parseFloat(e.target.value)))}
            className="w-40 accent-amber-500"
          />
          <span className="font-mono text-amber-400 tabular-nums">
            {nu.toExponential(1)}
          </span>
        </label>
        <button
          type="button"
          onClick={() => setPlaying((v) => !v)}
          className="rounded-md border border-gray-700 px-2 py-1 font-sans text-[11px] hover:border-amber-500/60"
        >
          {playing ? "⏸" : "▶"}
        </button>
        <button
          type="button"
          onClick={reset}
          className="rounded-md border border-gray-700 px-2 py-1 font-sans text-[11px] hover:border-amber-500/60"
        >
          ↺
        </button>
      </div>
      <p className="mt-1 text-[11px] font-sans leading-snug text-gray-400">
        Drag <Tex tex="\nu" /> toward <Tex tex="10^{-3}" /> and watch the
        smooth sinusoid steepen into a shock near <Tex tex="x=0.5" />. The
        red trace is the spatial residual{" "}
        <Tex tex="|u\,u_x - \nu\,u_{xx}|" /> — exactly what a PINN is asked to
        drive to zero. The residual concentrates pathologically at the shock,
        so PINN loss gradients become dominated by a single region. This is
        the mechanism Krishnapriyan et al. (2021) named and why shock-capturing
        classical solvers (WENO, Godunov) remain the tool of choice here.
      </p>
    </div>
  );
}

// ===========================================================================
// TAB 2: SPECTRAL BIAS.
//
// Train plain ReLU MLP and SIREN in parallel on the same triharmonic target.
// Plain MLP converges to low-frequency component only; SIREN gets all three
// frequencies. Tancik 2020 / Sitzmann 2020.
// ===========================================================================
const TARGET_PTS = 200;
function triharmonic(x: number): number {
  return (
    0.8 * Math.sin(2 * Math.PI * x) +
    0.4 * Math.sin(10 * Math.PI * x) +
    0.2 * Math.sin(50 * Math.PI * x)
  );
}

function SpectralBiasTab({ active }: { active: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lossRef = useRef<HTMLCanvasElement | null>(null);
  const reluNetRef = useRef<Net1D | null>(null);
  const sirenNetRef = useRef<Net1D | null>(null);
  const reluAdamRef = useRef<AdamBuf | null>(null);
  const sirenAdamRef = useRef<AdamBuf | null>(null);
  const [iter, setIter] = useState(0);
  const [reluLoss, setReluLoss] = useState<number[]>([]);
  const [sirenLoss, setSirenLoss] = useState<number[]>([]);
  const [training, setTraining] = useState(true);

  const reset = useCallback(() => {
    reluNetRef.current = createNet1D("relu");
    sirenNetRef.current = createNet1D("siren");
    const nParams = countParams1D(reluNetRef.current);
    reluAdamRef.current = freshAdam(nParams);
    sirenAdamRef.current = freshAdam(nParams);
    setIter(0);
    setReluLoss([]);
    setSirenLoss([]);
  }, []);

  useEffect(() => {
    reset();
  }, [reset]);

  useEffect(() => {
    if (!training || !active) return;
    const nParams = countParams1D(createNet1D("relu"));
    const gradBuf = new Float64Array(nParams);
    const BATCH = 32;
    const PER_TICK = 20;
    const id = window.setInterval(() => {
      const rn = reluNetRef.current;
      const sn = sirenNetRef.current;
      const rBuf = reluAdamRef.current;
      const sBuf = sirenAdamRef.current;
      if (!rn || !sn || !rBuf || !sBuf) return;
      let reluFrame = 0;
      let sirenFrame = 0;
      for (let it = 0; it < PER_TICK; it++) {
        // ReLU step
        gradBuf.fill(0);
        let rloss = 0;
        for (let b = 0; b < BATCH; b++) {
          const x = Math.random();
          rloss += backprop1D(rn, gradBuf, x * 2 - 1, triharmonic(x));
        }
        for (let i = 0; i < gradBuf.length; i++) gradBuf[i] /= BATCH;
        adamStep1D(rn, gradBuf, rBuf, 0.003);
        reluFrame = rloss / BATCH;
        // SIREN step
        gradBuf.fill(0);
        let sloss = 0;
        for (let b = 0; b < BATCH; b++) {
          const x = Math.random();
          sloss += backprop1D(sn, gradBuf, x * 2 - 1, triharmonic(x));
        }
        for (let i = 0; i < gradBuf.length; i++) gradBuf[i] /= BATCH;
        adamStep1D(sn, gradBuf, sBuf, 0.003);
        sirenFrame = sloss / BATCH;
      }
      setIter((v) => v + PER_TICK);
      setReluLoss((hist) => {
        const next = hist.concat([reluFrame]);
        return next.length > 300 ? next.slice(-300) : next;
      });
      setSirenLoss((hist) => {
        const next = hist.concat([sirenFrame]);
        return next.length > 300 ? next.slice(-300) : next;
      });
    }, 40);
    return () => window.clearInterval(id);
  }, [training, active]);

  // Render predictions.
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const W = c.width;
    const H = c.height;
    ctx.fillStyle = "#050509";
    ctx.fillRect(0, 0, W, H);
    // Axes
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (const yVal of [-1.2, -0.6, 0, 0.6, 1.2]) {
      const y = H / 2 - (yVal / 1.6) * (H / 2 - 8);
      ctx.moveTo(24, y);
      ctx.lineTo(W - 6, y);
    }
    ctx.stroke();
    const drawCurve = (
      fn: (x: number) => number,
      color: string,
      width = 1.5,
    ) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      for (let i = 0; i < TARGET_PTS; i++) {
        const x = i / (TARGET_PTS - 1);
        const v = fn(x);
        const px = 24 + x * (W - 30);
        const py = H / 2 - (v / 1.6) * (H / 2 - 8);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    };
    // Ground truth
    drawCurve(triharmonic, "rgba(255,255,255,0.28)", 1.2);
    // ReLU prediction
    const rn = reluNetRef.current;
    if (rn) {
      drawCurve((x) => forward1D(rn, x * 2 - 1).out, "#ef4444");
    }
    // SIREN prediction
    const sn = sirenNetRef.current;
    if (sn) {
      drawCurve((x) => forward1D(sn, x * 2 - 1).out, "#34d399");
    }
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
    // Legend
    ctx.font = "10px ui-monospace";
    ctx.fillStyle = "rgba(255,255,255,0.7)";
    ctx.fillText("target", 30, 18);
    ctx.fillStyle = "#ef4444";
    ctx.fillText("ReLU MLP", 80, 18);
    ctx.fillStyle = "#34d399";
    ctx.fillText("SIREN", 160, 18);

    // Loss curve
    const l = lossRef.current;
    if (l) {
      const lctx = l.getContext("2d");
      if (lctx) {
        const LW = l.width;
        const LH = l.height;
        lctx.fillStyle = "#050509";
        lctx.fillRect(0, 0, LW, LH);
        const series = [
          { data: reluLoss, color: "#ef4444" },
          { data: sirenLoss, color: "#34d399" },
        ];
        const all = reluLoss.concat(sirenLoss);
        const lo = Math.log10(Math.max(1e-5, Math.min(...all.filter((x) => x > 0))));
        const hi = Math.log10(Math.max(...all, 1));
        const span = Math.max(hi - lo, 0.3);
        lctx.strokeStyle = "#1f2937";
        lctx.lineWidth = 0.5;
        for (let g = 0; g <= 4; g++) {
          const y = 4 + ((LH - 8) * g) / 4;
          lctx.beginPath();
          lctx.moveTo(24, y);
          lctx.lineTo(LW - 4, y);
          lctx.stroke();
        }
        for (const s of series) {
          if (s.data.length < 2) continue;
          lctx.strokeStyle = s.color;
          lctx.lineWidth = 1.5;
          lctx.beginPath();
          for (let k = 0; k < s.data.length; k++) {
            const x = 24 + (k / Math.max(1, s.data.length - 1)) * (LW - 28);
            const l2 = Math.log10(Math.max(s.data[k], 1e-5));
            const y = LH - 4 - ((l2 - lo) / span) * (LH - 8);
            if (k === 0) lctx.moveTo(x, y);
            else lctx.lineTo(x, y);
          }
          lctx.stroke();
        }
        lctx.fillStyle = "#6b7280";
        lctx.font = "10px ui-monospace";
        lctx.fillText("MSE (log)", 4, 14);
        lctx.fillText(`iter ${iter}`, LW - 70, LH - 4);
        lctx.strokeStyle = "#1f2937";
        lctx.lineWidth = 1;
        lctx.strokeRect(0.5, 0.5, LW - 1, LH - 1);
      }
    }
  }, [iter, reluLoss, sirenLoss]);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-[11px]">
        <div className="font-sans text-gray-300">
          Target:{" "}
          <Tex tex="0.8\sin(2\pi x)+0.4\sin(10\pi x)+0.2\sin(50\pi x)" />
        </div>
        <div className="font-mono text-[10px] text-gray-500">
          iter = {iter}
        </div>
      </div>
      <canvas
        ref={canvasRef}
        width={640}
        height={200}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 200" }}
        className="rounded-md border border-gray-800"
      />
      <canvas
        ref={lossRef}
        width={640}
        height={120}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 120" }}
        className="rounded-md border border-gray-800"
      />
      <div className="mt-1 flex items-center gap-3 font-sans text-[11px] text-gray-400">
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
          ↺ reset both
        </button>
      </div>
      <p className="mt-1 text-[11px] font-sans leading-snug text-gray-400">
        Both networks are <Tex tex="1\to 20\to 20\to 1" /> with the same Adam
        optimizer and parameter count. The only difference is the activation:
        ReLU vs. <Tex tex="\sin(\omega_0 \cdot)" /> with{" "}
        <Tex tex="\omega_0 = 30" /> (SIREN, Sitzmann et al. 2020). The ReLU MLP
        fits the low-frequency bulk within a hundred iterations and then stalls
        — its NTK spectrum decays as <Tex tex="k^{-2}" />, making high
        frequencies exponentially slower to learn. SIREN's NTK is essentially
        flat across frequencies and it learns all three harmonics at
        comparable rates. This is why every modern PINN uses Fourier features
        or sinusoidal activations.
      </p>
    </div>
  );
}

// ===========================================================================
// TAB 3: LOSS-WEIGHT IMBALANCE.
//
// 1D Poisson: u''(x) = f(x) on [0, 1], with Dirichlet BC u(0) = u(1) = 0.
// Ground truth is a superposition of the fundamental modes. User controls
// log-lambda for the PDE residual vs data. At extremes the loss becomes
// trivially satisfied by one term and violates the other.
// ===========================================================================
const N_OBS = 8;
function groundTruthSol(x: number): number {
  return Math.sin(Math.PI * x) + 0.3 * Math.sin(3 * Math.PI * x);
}
function groundTruthF(x: number): number {
  // u'' for the ground truth above
  return (
    -Math.PI * Math.PI * Math.sin(Math.PI * x) -
    0.3 * 9 * Math.PI * Math.PI * Math.sin(3 * Math.PI * x)
  );
}

function LossImbalanceTab({ active }: { active: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const netRef = useRef<Net1D | null>(null);
  const adamRef = useRef<AdamBuf | null>(null);
  const [logLambda, setLogLambda] = useState(0); // log10(lambda_pde)
  const [iter, setIter] = useState(0);
  const [dataLoss, setDataLoss] = useState(0);
  const [pdeLoss, setPdeLoss] = useState(0);
  const [training, setTraining] = useState(true);
  const obsRef = useRef<{ x: number; y: number }[]>([]);

  const reset = useCallback(() => {
    netRef.current = createNet1D("siren");
    adamRef.current = freshAdam(countParams1D(netRef.current));
    // Sample N_OBS random noisy observations
    const obs: { x: number; y: number }[] = [];
    for (let i = 0; i < N_OBS; i++) {
      const x = 0.05 + 0.9 * Math.random();
      const y = groundTruthSol(x) + 0.02 * (Math.random() * 2 - 1);
      obs.push({ x, y });
    }
    obsRef.current = obs;
    setIter(0);
  }, []);

  useEffect(() => {
    reset();
  }, [reset]);

  useEffect(() => {
    if (!training || !active) return;
    const nParams = countParams1D(createNet1D("siren"));
    const gradBuf = new Float64Array(nParams);
    const H_FD = 1e-3;
    const PER_TICK = 24;
    const id = window.setInterval(() => {
      const n = netRef.current;
      const buf = adamRef.current;
      if (!n || !buf) return;
      const lambda = Math.pow(10, logLambda);
      let dSum = 0;
      let pSum = 0;
      for (let it = 0; it < PER_TICK; it++) {
        gradBuf.fill(0);
        // Data term: observations + zero Dirichlet BC at 0 and 1
        const obs = obsRef.current;
        for (const { x, y } of obs) {
          dSum += backprop1D(n, gradBuf, x * 2 - 1, y);
        }
        // BC at both ends
        dSum += backprop1D(n, gradBuf, -1, 0);
        dSum += backprop1D(n, gradBuf, +1, 0);
        // PDE residual at random collocation points. Compute u''(x) via
        // finite differences of the network output; use the resulting
        // residual as a soft MSE target of 0. We scale by lambda.
        const N_COLL = 16;
        for (let c = 0; c < N_COLL; c++) {
          const x = Math.random();
          const xm = x - H_FD;
          const xp = x + H_FD;
          const uM = forward1D(n, xm * 2 - 1).out;
          const uP = forward1D(n, xp * 2 - 1).out;
          const u0 = forward1D(n, x * 2 - 1).out;
          const uxx = (uP - 2 * u0 + uM) / (H_FD * H_FD);
          const f = groundTruthF(x);
          const residual = uxx - f; // should be 0
          // Finite-difference gradient surrogate: push u0 toward a target
          // that reduces the residual. The proper derivative of residual
          // w.r.t. theta needs second-order autograd; we approximate with
          // a scaled MSE target at the collocation point.
          const target = u0 - 0.01 * residual * lambda;
          pSum += residual * residual;
          backprop1D(n, gradBuf, x * 2 - 1, target);
        }
        const BATCH_TOTAL = obs.length + 2 + N_COLL;
        for (let i = 0; i < gradBuf.length; i++) gradBuf[i] /= BATCH_TOTAL;
        adamStep1D(n, gradBuf, buf, 0.003);
      }
      setDataLoss(dSum / PER_TICK / (obsRef.current.length + 2));
      setPdeLoss(pSum / PER_TICK / 16);
      setIter((v) => v + PER_TICK);
    }, 40);
    return () => window.clearInterval(id);
  }, [training, logLambda, active]);

  // Render
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const W = c.width;
    const H = c.height;
    ctx.fillStyle = "#050509";
    ctx.fillRect(0, 0, W, H);
    // Axes
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (const yVal of [-1.2, -0.6, 0, 0.6, 1.2]) {
      const y = H / 2 - (yVal / 1.6) * (H / 2 - 8);
      ctx.moveTo(24, y);
      ctx.lineTo(W - 6, y);
    }
    ctx.stroke();
    // Ground truth
    ctx.strokeStyle = "rgba(255,255,255,0.3)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const x = i / 200;
      const v = groundTruthSol(x);
      const px = 24 + x * (W - 30);
      const py = H / 2 - (v / 1.6) * (H / 2 - 8);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    // Network prediction
    const n = netRef.current;
    if (n) {
      ctx.strokeStyle = "#60a5fa";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i <= 200; i++) {
        const x = i / 200;
        const v = forward1D(n, x * 2 - 1).out;
        const px = 24 + x * (W - 30);
        const py = H / 2 - (v / 1.6) * (H / 2 - 8);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    // Observation dots
    for (const { x, y } of obsRef.current) {
      const px = 24 + x * (W - 30);
      const py = H / 2 - (y / 1.6) * (H / 2 - 8);
      ctx.fillStyle = "#fbbf24";
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    // BC dots at endpoints
    ctx.fillStyle = "#fbbf24";
    const pyBC = H / 2;
    ctx.beginPath();
    ctx.arc(24, pyBC, 3, 0, Math.PI * 2);
    ctx.arc(W - 6, pyBC, 3, 0, Math.PI * 2);
    ctx.fill();
    // Legend
    ctx.font = "10px ui-monospace";
    ctx.fillStyle = "rgba(255,255,255,0.7)";
    ctx.fillText("truth", 30, 18);
    ctx.fillStyle = "#60a5fa";
    ctx.fillText("PINN pred", 80, 18);
    ctx.fillStyle = "#fbbf24";
    ctx.fillText("obs + BC", 160, 18);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  }, [iter]);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-[11px]">
        <div className="font-sans text-gray-300">
          <Tex tex="u''(x) = f(x)" />
          <span className="ml-2 text-gray-500">
            on <Tex tex="[0,1]" />, Dirichlet <Tex tex="u(0)=u(1)=0" />
          </span>
        </div>
        <div className="font-mono text-[10px] text-gray-500">
          iter {iter} · data {dataLoss.toExponential(1)} · residual{" "}
          {pdeLoss.toExponential(1)}
        </div>
      </div>
      <canvas
        ref={canvasRef}
        width={640}
        height={220}
        style={{ width: "100%", maxWidth: 640, aspectRatio: "640 / 220" }}
        className="rounded-md border border-gray-800"
      />
      <div className="mt-1 flex flex-wrap items-center gap-3 font-sans text-[10px] text-gray-400">
        <label className="flex items-center gap-2">
          <span className="w-32 uppercase tracking-wider text-gray-500">
            <Tex tex="\log_{10} \lambda_{\text{PDE}}" />
          </span>
          <input
            type="range"
            min={-3}
            max={3}
            step={0.1}
            value={logLambda}
            onChange={(e) => setLogLambda(parseFloat(e.target.value))}
            className="w-40 accent-amber-500"
          />
          <span className="font-mono text-amber-400 tabular-nums">
            λ = {Math.pow(10, logLambda).toFixed(logLambda < 0 ? 3 : 1)}
          </span>
        </label>
        <button
          type="button"
          onClick={() => setTraining((v) => !v)}
          className="rounded-md border border-gray-700 px-2 py-1 font-sans text-[11px] hover:border-amber-500/60"
        >
          {training ? "⏸" : "▶"}
        </button>
        <button
          type="button"
          onClick={reset}
          className="rounded-md border border-gray-700 px-2 py-1 font-sans text-[11px] hover:border-amber-500/60"
        >
          ↺
        </button>
      </div>
      <p className="mt-1 text-[11px] font-sans leading-snug text-gray-400">
        Drag <Tex tex="\lambda_{\text{PDE}}" /> across six decades. Near{" "}
        <Tex tex="\lambda \to 0" /> the PINN ignores the equation and
        overfits the sparse observations; near{" "}
        <Tex tex="\lambda \to 10^3" /> it ignores the data and trivially sets{" "}
        <Tex tex="u \equiv 0" /> (a zero-residual, zero-data solution the
        Dirichlet BC also admits). The goldilocks zone around{" "}
        <Tex tex="\lambda \approx 1" /> is narrow and highly problem-dependent —
        which is exactly what Wang, Teng & Perdikaris (2021) argued via an NTK
        eigenvalue-spectrum analysis and why they proposed online rescaling by
        the kernel trace ratio instead of manual tuning.
      </p>
    </div>
  );
}

// ===========================================================================
// Outer tabbed container.
// ===========================================================================
type Tab = "burgers" | "spectral" | "imbalance";

export function PinnFailureZoo() {
  const [tab, setTab] = useState<Tab>("burgers");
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

  return (
    <div
      ref={containerRef}
      className={
        "w-full border border-gray-800 bg-gray-950 p-3 sm:p-4 " +
        (isFullscreen ? "overflow-auto rounded-none" : "overflow-hidden rounded-xl")
      }
    >
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <div className="text-xs font-sans font-semibold text-gray-100">
            PINN Failure-Mode Zoo
          </div>
          <div className="text-[10px] font-sans text-gray-500">
            three live demos of where PINNs break · each fits in 10 seconds of
            watching
          </div>
        </div>
        <div className="flex items-baseline gap-2 font-mono text-[10px] text-gray-500">
          <button
            type="button"
            onClick={toggleFullscreen}
            className="rounded-md border border-gray-700 bg-gray-950 px-2.5 py-1 text-[11px] font-sans text-gray-200 hover:border-amber-500/60 hover:bg-amber-500/5 transition-colors"
          >
            {isFullscreen ? "\u22A0 exit" : "\u26F6 fullscreen"}
          </button>
          Robby Sneiderman ·{" "}
          <a
            href="https://github.com/Robby955"
            target="_blank"
            rel="noopener noreferrer"
            className="underline decoration-gray-700 underline-offset-2 hover:text-gray-400"
          >
            @Robby955
          </a>
        </div>
      </div>
      <div className="mb-3 flex flex-wrap gap-1">
        {(
          [
            ["burgers", "1 · Burgers shock"],
            ["spectral", "2 · Spectral bias"],
            ["imbalance", "3 · Loss imbalance"],
          ] as const
        ).map(([k, label]) => (
          <button
            key={k}
            type="button"
            onClick={() => setTab(k)}
            className={
              "rounded-md border px-2 py-1 text-[11px] font-sans transition-colors " +
              (tab === k
                ? "border-amber-500/60 bg-amber-500/10 text-amber-200"
                : "border-gray-800 bg-gray-950 text-gray-400 hover:border-gray-700")
            }
          >
            {label}
          </button>
        ))}
      </div>
      <div style={{ display: tab === "burgers" ? "block" : "none" }}>
        <BurgersTab active={tab === "burgers"} />
      </div>
      <div style={{ display: tab === "spectral" ? "block" : "none" }}>
        <SpectralBiasTab active={tab === "spectral"} />
      </div>
      <div style={{ display: tab === "imbalance" ? "block" : "none" }}>
        <LossImbalanceTab active={tab === "imbalance"} />
      </div>
    </div>
  );
}
