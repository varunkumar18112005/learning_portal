import { Pause, Play, RotateCcw, StepForward } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Readout, Segmented, Slider, Toggle, VizButton, VizFrame, fmt } from "./common";
import { DOMAIN, SURFACES, heatColor, hessianEig, type Surface } from "./surfaces";

interface Step {
  t: number;
  x: number;
  y: number;
  gx: number;
  gy: number;
  loss: number;
}

function runGD(s: Surface, start: [number, number], lr: number, beta: number, steps: number): { path: Step[]; diverged: boolean } {
  let [x, y] = start;
  let vx = 0, vy = 0;
  const path: Step[] = [];
  for (let t = 0; t <= steps; t++) {
    const [gx, gy] = s.grad(x, y);
    path.push({ t, x, y, gx, gy, loss: s.f(x, y) });
    if (!Number.isFinite(x) || Math.abs(x) > 50 || Math.abs(y) > 50) return { path, diverged: true };
    if (Math.hypot(gx, gy) < 1e-6) break;
    vx = beta * vx + gx;
    vy = beta * vy + gy;
    x -= lr * vx;
    y -= lr * vy;
  }
  return { path, diverged: false };
}

const W = 520, H = 360;

function Surface3D({ s, path, upto, az, el, onRotate }: { s: Surface; path: Step[]; upto: number; az: number; el: number; onRotate: (daz: number, del: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr;
    cv.height = H * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
    const scale = 105;
    const zNorm = (z: number) => Math.min(z, s.zMax) / s.zMax;
    // Orthographic camera: rotate by azimuth around the vertical axis, then tilt by elevation.
    // Far points (large Y) move up the screen; depth is used for painter's-algorithm sorting.
    const proj = (x: number, y: number, z: number) => {
      const X = (x / DOMAIN) * ca - (y / DOMAIN) * sa;
      const Y = (x / DOMAIN) * sa + (y / DOMAIN) * ca;
      const Z = zNorm(z) * 1.1 - 0.4;
      return { sx: W / 2 + X * scale * 1.35, sy: H / 2 + 20 - (Y * se + Z * ce) * scale, depth: Y * ce - Z * se };
    };
    const N = 34;
    const quads: { pts: { sx: number; sy: number }[]; depth: number; z: number }[] = [];
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const x0 = -DOMAIN + (2 * DOMAIN * i) / N, x1 = -DOMAIN + (2 * DOMAIN * (i + 1)) / N;
        const y0 = -DOMAIN + (2 * DOMAIN * j) / N, y1 = -DOMAIN + (2 * DOMAIN * (j + 1)) / N;
        const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([a, b]) => proj(a, b, s.f(a, b)));
        const zc = s.f((x0 + x1) / 2, (y0 + y1) / 2);
        quads.push({ pts: corners, depth: corners.reduce((acc, c) => acc + c.depth, 0) / 4, z: zc });
      }
    }
    quads.sort((a, b) => b.depth - a.depth);
    for (const q of quads) {
      const [r, g, b] = heatColor(zNorm(q.z));
      ctx.beginPath();
      ctx.moveTo(q.pts[0].sx, q.pts[0].sy);
      for (let k = 1; k < 4; k++) ctx.lineTo(q.pts[k].sx, q.pts[k].sy);
      ctx.closePath();
      ctx.fillStyle = `rgba(${r},${g},${b},0.92)`;
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.10)";
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }
    // Path
    const pts = path.slice(0, upto + 1).filter((p) => Math.abs(p.x) <= DOMAIN * 1.5 && Math.abs(p.y) <= DOMAIN * 1.5);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.beginPath();
    pts.forEach((p, i) => {
      const q = proj(p.x, p.y, s.f(p.x, p.y) + 0.02 * s.zMax);
      if (i === 0) ctx.moveTo(q.sx, q.sy);
      else ctx.lineTo(q.sx, q.sy);
    });
    ctx.stroke();
    pts.forEach((p, i) => {
      const q = proj(p.x, p.y, s.f(p.x, p.y) + 0.02 * s.zMax);
      ctx.beginPath();
      ctx.arc(q.sx, q.sy, i === pts.length - 1 ? 5 : 2.2, 0, Math.PI * 2);
      ctx.fillStyle = i === pts.length - 1 ? "#ff5d73" : "#ffffff";
      ctx.fill();
    });
  }, [s, path, upto, az, el]);

  return (
    <canvas
      ref={ref}
      style={{ width: "100%", aspectRatio: `${W}/${H}`, touchAction: "none" }}
      className="cursor-grab rounded-lg bg-bg-elev active:cursor-grabbing"
      onPointerDown={(e) => {
        drag.current = { x: e.clientX, y: e.clientY };
        (e.target as HTMLElement).setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!drag.current) return;
        onRotate((e.clientX - drag.current.x) * 0.01, (e.clientY - drag.current.y) * 0.006);
        drag.current = { x: e.clientX, y: e.clientY };
      }}
      onPointerUp={() => (drag.current = null)}
      aria-label="3D loss surface. Drag to rotate."
    />
  );
}

function Contour({ s, path, upto, onPick }: { s: Surface; path: Step[]; upto: number; onPick: (x: number, y: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const S = 260;
  useEffect(() => {
    const cv = ref.current!;
    const dpr = window.devicePixelRatio || 1;
    cv.width = S * dpr;
    cv.height = S * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const img = ctx.createImageData(S, S);
    const zs: number[] = [];
    for (let py = 0; py < S; py++) {
      for (let px = 0; px < S; px++) {
        const x = -DOMAIN + (2 * DOMAIN * px) / S, y = DOMAIN - (2 * DOMAIN * py) / S;
        const z = Math.min(1, Math.sqrt(Math.max(0, s.f(x, y) - (s.key === "two-minima" ? -0.4 : 0)) / s.zMax));
        zs.push(z);
        // contour bands
        const band = Math.abs((z * 14) % 1 - 0.5) < 0.04;
        const [r, g, b] = heatColor(z);
        const i = (py * S + px) * 4;
        img.data[i] = band ? 255 : r;
        img.data[i + 1] = band ? 255 : g;
        img.data[i + 2] = band ? 255 : b;
        img.data[i + 3] = band ? 140 : 255;
      }
    }
    const tmp = document.createElement("canvas");
    tmp.width = S;
    tmp.height = S;
    tmp.getContext("2d")!.putImageData(img, 0, 0);
    ctx.drawImage(tmp, 0, 0);
    const toPx = (x: number, y: number) => [((x + DOMAIN) / (2 * DOMAIN)) * S, ((DOMAIN - y) / (2 * DOMAIN)) * S];
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    path.slice(0, upto + 1).forEach((p, i) => {
      const [a, b] = toPx(p.x, p.y);
      if (i === 0) ctx.moveTo(a, b);
      else ctx.lineTo(a, b);
    });
    ctx.stroke();
    const cur = path[Math.min(upto, path.length - 1)];
    if (cur) {
      const [a, b] = toPx(cur.x, cur.y);
      ctx.beginPath();
      ctx.arc(a, b, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "#ff5d73";
      ctx.fill();
      // negative gradient arrow
      const g = Math.hypot(cur.gx, cur.gy) || 1;
      const len = 22;
      ctx.strokeStyle = "#7CFFB2";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(a, b);
      ctx.lineTo(a - (cur.gx / g) * len, b + (cur.gy / g) * len);
      ctx.stroke();
    }
  }, [s, path, upto]);
  return (
    <div>
      <canvas
        ref={ref}
        style={{ width: "100%", maxWidth: S, aspectRatio: "1" }}
        className="cursor-crosshair rounded-lg"
        onClick={(e) => {
          const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
          const x = -DOMAIN + ((e.clientX - r.left) / r.width) * 2 * DOMAIN;
          const y = DOMAIN - ((e.clientY - r.top) / r.height) * 2 * DOMAIN;
          onPick(Math.round(x * 100) / 100, Math.round(y * 100) / 100);
        }}
      />
      <p className="mt-1 text-[11px] text-subtle">Top view (contours). Click to set the start point. Green arrow = −∇L.</p>
    </div>
  );
}

export default function GradientDescentViz() {
  const [surfaceKey, setSurfaceKey] = useState("bowl");
  const s = SURFACES.find((x) => x.key === surfaceKey)!;
  const [lr, setLr] = useState(0.1);
  const [useMomentum, setUseMomentum] = useState(false);
  const [beta, setBeta] = useState(0.9);
  const [start, setStart] = useState<[number, number]>(s.start);
  const [upto, setUpto] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [az, setAz] = useState(-0.7);
  const [el, setEl] = useState(0.95);
  const maxSteps = 150;

  useEffect(() => {
    setStart(s.start);
  }, [s]);
  const { path, diverged } = useMemo(() => runGD(s, start, lr, useMomentum ? beta : 0, maxSteps), [s, start, lr, useMomentum, beta]);
  useEffect(() => {
    setUpto(0);
    setPlaying(false);
  }, [path]);
  useEffect(() => {
    if (!playing) return;
    if (upto >= path.length - 1) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => setUpto((u) => u + 1), 90);
    return () => clearTimeout(t);
  }, [playing, upto, path.length]);

  const cur = path[Math.min(upto, path.length - 1)];
  const [lmax] = hessianEig(s, s.minimum?.[0] ?? cur.x, s.minimum?.[1] ?? cur.y);
  const converged = !diverged && path.length - 1 < maxSteps;
  const rows = path.slice(Math.max(0, upto - 5), upto + 1);

  return (
    <VizFrame
      title="Gradient descent on a 3-D loss surface"
      subtitle={s.formula}
      controls={
        <>
          <Segmented label="Surface" value={surfaceKey} onChange={setSurfaceKey} options={SURFACES.map((x) => ({ value: x.key, label: x.label }))} />
          <Slider label="Learning rate η" value={lr} min={0.005} max={1.2} step={0.005} onChange={setLr} />
          <Toggle label="Momentum" checked={useMomentum} onChange={setUseMomentum} />
          {useMomentum && <Slider label="Momentum β" value={beta} min={0} max={0.99} step={0.01} onChange={setBeta} />}
          <div className="flex flex-wrap gap-2">
            <VizButton primary onClick={() => (upto >= path.length - 1 ? (setUpto(0), setPlaying(true)) : setPlaying((p) => !p))}>
              {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {playing ? "Pause" : "Run"}
            </VizButton>
            <VizButton onClick={() => setUpto((u) => Math.min(u + 1, path.length - 1))} disabled={upto >= path.length - 1}>
              <StepForward className="h-3.5 w-3.5" /> Step
            </VizButton>
            <VizButton onClick={() => setUpto(0)}>
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </VizButton>
          </div>
          <Readout
            items={[
              ["Iteration", `${cur.t} / ${path.length - 1}`],
              ["θ = (x, y)", `${fmt(cur.x, 2)}, ${fmt(cur.y, 2)}`],
              ["L(θ)", fmt(cur.loss, 4)],
              ["‖∇L‖", fmt(Math.hypot(cur.gx, cur.gy), 4)],
              [s.minimum ? "2/λmax at min" : "2/λmax here", fmt(2 / lmax, 3)],
              ["Status", diverged ? "diverged" : converged ? "converged" : "max steps"],
            ]}
          />
          {diverged && <p className="rounded-md bg-danger-soft p-2 text-xs text-danger">The learning rate exceeds the stability limit: each step overshoots further than the last.</p>}
        </>
      }
      footer={
        <div className="overflow-x-auto">
          <table className="w-full min-w-[480px] font-mono text-[11px]">
            <thead className="text-subtle">
              <tr>
                <th className="text-left font-normal">t</th>
                <th className="text-right font-normal">x</th>
                <th className="text-right font-normal">y</th>
                <th className="text-right font-normal">∂L/∂x</th>
                <th className="text-right font-normal">∂L/∂y</th>
                <th className="text-right font-normal">x − η·v</th>
                <th className="text-right font-normal">L</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => {
                const next = path[r.t + 1];
                return (
                  <tr key={r.t} className={i === rows.length - 1 ? "text-fg" : "text-muted"}>
                    <td>{r.t}</td>
                    <td className="text-right">{fmt(r.x)}</td>
                    <td className="text-right">{fmt(r.y)}</td>
                    <td className="text-right">{fmt(r.gx)}</td>
                    <td className="text-right">{fmt(r.gy)}</td>
                    <td className="text-right">{next ? fmt(next.x) : "—"}</td>
                    <td className="text-right">{fmt(r.loss, 4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-2 font-sans text-xs text-muted">
            Update: v ← {useMomentum ? `${beta}·v + ∇L` : "∇L"}, θ ← θ − {lr}·v. Drag the 3-D view to rotate.
          </p>
        </div>
      }
    >
      <div className="grid gap-3 md:grid-cols-[1fr_auto]">
        <Surface3D s={s} path={path} upto={upto} az={az} el={el} onRotate={(da, de) => { setAz((a) => a + da); setEl((e) => Math.max(0.2, Math.min(1.45, e + de))); }} />
        <Contour s={s} path={path} upto={upto} onPick={(x, y) => setStart([x, y])} />
      </div>
    </VizFrame>
  );
}
