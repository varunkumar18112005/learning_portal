import { useState } from "react";
import { Axes, C, Readout, Segmented, Slider, VizFrame, fmt, linScale, range } from "./common";

const FUNCS: Record<string, { label: string; f: (x: number) => number; df: (x: number) => number; dfText: string }> = {
  square: { label: "x²", f: (x) => x * x, df: (x) => 2 * x, dfText: "2x" },
  cubic: { label: "x³ − 3x", f: (x) => x ** 3 - 3 * x, df: (x) => 3 * x * x - 3, dfText: "3x² − 3" },
  sin: { label: "sin x", f: Math.sin, df: Math.cos, dfText: "cos x" },
  sigmoid: { label: "σ(x)", f: (x) => 1 / (1 + Math.exp(-x)), df: (x) => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); }, dfText: "σ(x)(1 − σ(x))" },
  exp: { label: "eˣ", f: Math.exp, df: Math.exp, dfText: "eˣ" },
};

export default function DerivativeViz() {
  const [fn, setFn] = useState("cubic");
  const [x0, setX0] = useState(1.5);
  const [h, setH] = useState(1);
  const F = FUNCS[fn];
  const W = 460, H = 320;
  const x = linScale(-3, 3, 0, W), y = linScale(-4, 4, H, 0);
  const xs = range(-3, 3, 0.02);
  const path = xs.map((v, i) => `${i ? "L" : "M"}${x(v)},${y(Math.max(-10, Math.min(10, F.f(v))))}`).join("");
  const slope = F.df(x0);
  const secant = (F.f(x0 + h) - F.f(x0)) / h;
  const line = (m: number) => `M${x(-3)},${y(F.f(x0) + m * (-3 - x0))} L${x(3)},${y(F.f(x0) + m * (3 - x0))}`;

  return (
    <VizFrame
      title="From secant to tangent: the derivative"
      subtitle={`f(x) = ${F.label}, f′(x) = ${F.dfText}`}
      controls={
        <>
          <Segmented label="Function" value={fn} onChange={setFn} options={Object.entries(FUNCS).map(([k, v]) => ({ value: k, label: v.label }))} />
          <Slider label="Point x₀" value={x0} min={-2.5} max={2.5} step={0.05} onChange={setX0} />
          <Slider label="Step h" value={h} min={0.001} max={2} step={0.001} onChange={setH} format={(v) => v.toFixed(3)} />
          <Readout
            items={[
              ["f(x₀)", fmt(F.f(x0))],
              ["Secant slope [f(x₀+h)−f(x₀)]/h", fmt(secant)],
              ["Tangent slope f′(x₀)", fmt(slope)],
              ["Error", fmt(Math.abs(secant - slope), 5)],
            ]}
          />
          <p className="text-xs text-muted">As h → 0 the secant (violet) converges to the tangent (green). That limit is the derivative — the local rate of change gradient descent follows.</p>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg bg-bg-elev">
        <Axes x={x} y={y} width={W} height={H} xTicks={[-3, -2, -1, 0, 1, 2, 3]} yTicks={[-4, -2, 0, 2, 4]} />
        <path d={path} fill="none" stroke={C.primary} strokeWidth={2.5} />
        <path d={line(secant)} stroke={C.accent} strokeWidth={1.5} strokeDasharray="6 4" />
        <path d={line(slope)} stroke={C.success} strokeWidth={2} />
        <circle cx={x(x0)} cy={y(F.f(x0))} r={5} fill={C.danger} />
        <circle cx={x(x0 + h)} cy={y(F.f(x0 + h))} r={4} fill={C.accent} />
      </svg>
    </VizFrame>
  );
}
