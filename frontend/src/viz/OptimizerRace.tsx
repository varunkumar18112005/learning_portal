import { Play, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Readout, Segmented, Slider, VizButton, VizFrame, fmt } from "./common";
import { DOMAIN, SURFACES, heatColor } from "./surfaces";

type Opt = "sgd" | "momentum" | "rmsprop" | "adam";
const OPTS: { key: Opt; label: string; color: string }[] = [
  { key: "sgd", label: "SGD", color: "#ffffff" },
  { key: "momentum", label: "Momentum", color: "#7CFFB2" },
  { key: "rmsprop", label: "RMSProp", color: "#ffd166" },
  { key: "adam", label: "Adam", color: "#ff6b9a" },
];

function simulate(opt: Opt, grad: (x: number, y: number) => [number, number], start: [number, number], lr: number, steps: number, noise: number) {
  let [x, y] = start;
  let mx = 0, my = 0, vx = 0, vy = 0;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 2;
  const path: [number, number][] = [[x, y]];
  for (let t = 1; t <= steps; t++) {
    let [gx, gy] = grad(x, y);
    gx += noise * rnd();
    gy += noise * rnd();
    if (opt === "sgd") {
      x -= lr * gx;
      y -= lr * gy;
    } else if (opt === "momentum") {
      mx = 0.9 * mx + gx;
      my = 0.9 * my + gy;
      x -= lr * mx;
      y -= lr * my;
    } else if (opt === "rmsprop") {
      vx = 0.9 * vx + 0.1 * gx * gx;
      vy = 0.9 * vy + 0.1 * gy * gy;
      x -= (lr * gx) / (Math.sqrt(vx) + eps);
      y -= (lr * gy) / (Math.sqrt(vy) + eps);
    } else {
      mx = b1 * mx + (1 - b1) * gx;
      my = b1 * my + (1 - b1) * gy;
      vx = b2 * vx + (1 - b2) * gx * gx;
      vy = b2 * vy + (1 - b2) * gy * gy;
      const mhx = mx / (1 - b1 ** t), mhy = my / (1 - b1 ** t);
      const vhx = vx / (1 - b2 ** t), vhy = vy / (1 - b2 ** t);
      x -= (lr * mhx) / (Math.sqrt(vhx) + eps);
      y -= (lr * mhy) / (Math.sqrt(vhy) + eps);
    }
    if (!Number.isFinite(x) || Math.abs(x) > 1e3) break;
    path.push([x, y]);
  }
  return path;
}

export default function OptimizerRace() {
  const [surfaceKey, setSurfaceKey] = useState("rosenbrock");
  const s = SURFACES.find((x) => x.key === surfaceKey)!;
  const [lrSgd, setLrSgd] = useState(0.02);
  const [lrAdaptive, setLrAdaptive] = useState(0.05);
  const [noise, setNoise] = useState(0);
  const [t, setT] = useState(200);
  const ref = useRef<HTMLCanvasElement>(null);
  const S = 420;
  const steps = 200;

  const paths = useMemo(
    () => Object.fromEntries(OPTS.map((o) => [o.key, simulate(o.key, s.grad, s.start, o.key === "sgd" || o.key === "momentum" ? lrSgd : lrAdaptive, steps, noise)])) as Record<Opt, [number, number][]>,
    [s, lrSgd, lrAdaptive, noise],
  );

  useEffect(() => {
    const cv = ref.current!;
    const dpr = window.devicePixelRatio || 1;
    cv.width = S * dpr;
    cv.height = S * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const img = ctx.createImageData(S, S);
    for (let py = 0; py < S; py++)
      for (let px = 0; px < S; px++) {
        const x = -DOMAIN + (2 * DOMAIN * px) / S, y = DOMAIN - (2 * DOMAIN * py) / S;
        const z = Math.min(1, Math.sqrt(Math.max(0, s.f(x, y) + 0.4) / s.zMax));
        const band = Math.abs(((z * 16) % 1) - 0.5) < 0.035;
        const [r, g, b] = heatColor(z);
        const i = (py * S + px) * 4;
        img.data[i] = band ? 230 : r;
        img.data[i + 1] = band ? 230 : g;
        img.data[i + 2] = band ? 230 : b;
        img.data[i + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
    // putImageData ignores the transform: redraw at device scale.
    if (dpr !== 1) {
      const tmp = document.createElement("canvas");
      tmp.width = S;
      tmp.height = S;
      tmp.getContext("2d")!.putImageData(img, 0, 0);
      ctx.clearRect(0, 0, S, S);
      ctx.drawImage(tmp, 0, 0);
    }
    const toPx = (x: number, y: number) => [((x + DOMAIN) / (2 * DOMAIN)) * S, ((DOMAIN - y) / (2 * DOMAIN)) * S];
    for (const o of OPTS) {
      const p = paths[o.key].slice(0, t + 1);
      ctx.strokeStyle = o.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      p.forEach(([x, y], i) => {
        const [a, b] = toPx(x, y);
        if (i === 0) ctx.moveTo(a, b);
        else ctx.lineTo(a, b);
      });
      ctx.stroke();
      const last = p[p.length - 1];
      const [a, b] = toPx(last[0], last[1]);
      ctx.fillStyle = o.color;
      ctx.beginPath();
      ctx.arc(a, b, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    if (s.minimum) {
      const [a, b] = toPx(...s.minimum);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(a - 6, b - 6);
      ctx.lineTo(a + 6, b + 6);
      ctx.moveTo(a + 6, b - 6);
      ctx.lineTo(a - 6, b + 6);
      ctx.stroke();
    }
  }, [s, paths, t]);

  return (
    <VizFrame
      title="Optimizer race"
      subtitle={`${s.formula} · same start, ${steps} steps`}
      controls={
        <>
          <Segmented label="Surface" value={surfaceKey} onChange={setSurfaceKey} options={SURFACES.map((x) => ({ value: x.key, label: x.label }))} />
          <Slider label="η for SGD & Momentum" value={lrSgd} min={0.001} max={0.2} step={0.001} onChange={setLrSgd} />
          <Slider label="η for RMSProp & Adam" value={lrAdaptive} min={0.005} max={0.3} step={0.005} onChange={setLrAdaptive} />
          <Slider label="Gradient noise (mini-batch)" value={noise} min={0} max={5} step={0.1} onChange={setNoise} />
          <Slider label="Show steps" value={t} min={1} max={steps} step={1} onChange={setT} />
          <div className="flex gap-2">
            <VizButton primary onClick={() => { setT(1); let k = 1; const id = setInterval(() => { k += 3; setT(Math.min(k, steps)); if (k >= steps) clearInterval(id); }, 30); }}>
              <Play className="h-3.5 w-3.5" /> Replay
            </VizButton>
            <VizButton onClick={() => setT(steps)}><RotateCcw className="h-3.5 w-3.5" /> End</VizButton>
          </div>
          <Readout items={OPTS.map((o) => { const p = paths[o.key][Math.min(t, paths[o.key].length - 1)]; return [o.label, fmt(s.f(p[0], p[1]), 4)] as [string, string]; })} />
        </>
      }
      footer={
        <div className="flex flex-wrap gap-4">
          {OPTS.map((o) => (
            <span key={o.key} className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: o.color, outline: "1px solid var(--border-strong)" }} /> {o.label}
            </span>
          ))}
          <span className="text-subtle">Readout shows the loss each optimiser has reached.</span>
        </div>
      }
    >
      <canvas ref={ref} style={{ width: "100%", maxWidth: S, aspectRatio: "1" }} className="mx-auto block rounded-lg" />
    </VizFrame>
  );
}
