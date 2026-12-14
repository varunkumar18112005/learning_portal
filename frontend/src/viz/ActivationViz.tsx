import { useState } from "react";
import { Axes, C, Readout, Slider, Toggle, VizFrame, fmt, linScale, range } from "./common";

const erf = (x: number) => {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
};
const sig = (x: number) => 1 / (1 + Math.exp(-x));
const ACTS = [
  { key: "sigmoid", label: "Sigmoid", color: "var(--chart-1)", f: sig, df: (x: number) => sig(x) * (1 - sig(x)) },
  { key: "tanh", label: "Tanh", color: "var(--chart-2)", f: Math.tanh, df: (x: number) => 1 - Math.tanh(x) ** 2 },
  { key: "relu", label: "ReLU", color: "var(--chart-3)", f: (x: number) => Math.max(0, x), df: (x: number) => (x > 0 ? 1 : 0) },
  { key: "leaky", label: "Leaky ReLU (0.1)", color: "var(--chart-4)", f: (x: number) => (x > 0 ? x : 0.1 * x), df: (x: number) => (x > 0 ? 1 : 0.1) },
  { key: "gelu", label: "GELU", color: "var(--chart-5)", f: (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2)), df: (x: number) => 0.5 * (1 + erf(x / Math.SQRT2)) + (x * Math.exp(-x * x / 2)) / Math.sqrt(2 * Math.PI) },
];

export default function ActivationViz() {
  const [on, setOn] = useState<Record<string, boolean>>({ sigmoid: true, tanh: true, relu: true, leaky: false, gelu: true });
  const [deriv, setDeriv] = useState(false);
  const [x0, setX0] = useState(1);
  const W = 460, H = 300;
  const x = linScale(-5, 5, 0, W), y = linScale(-1.5, 3, H, 0);
  const xs = range(-5, 5, 0.05);
  return (
    <VizFrame
      title="Activation functions"
      subtitle={deriv ? "Showing derivatives — what backpropagation multiplies by" : "Showing f(z)"}
      controls={
        <>
          {ACTS.map((a) => <Toggle key={a.key} label={a.label} checked={on[a.key]} onChange={(v) => setOn({ ...on, [a.key]: v })} />)}
          <Toggle label="Plot derivatives f′(z)" checked={deriv} onChange={setDeriv} />
          <Slider label="Input z" value={x0} min={-5} max={5} step={0.1} onChange={setX0} />
          <Readout items={ACTS.filter((a) => on[a.key]).map((a) => [a.label, `${fmt(a.f(x0), 3)} / f′ ${fmt(a.df(x0), 3)}`] as [string, string])} />
          <p className="text-xs text-muted">Sigmoid's derivative never exceeds 0.25: stacking many sigmoid layers multiplies small numbers and gradients vanish. ReLU passes gradient 1 for positive inputs, which is why it trains deep networks well.</p>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg bg-bg-elev">
        <Axes x={x} y={y} width={W} height={H} xTicks={[-4, -2, 0, 2, 4]} yTicks={[-1, 0, 1, 2, 3]} xLabel="z" />
        {ACTS.filter((a) => on[a.key]).map((a) => (
          <path key={a.key} d={xs.map((v, i) => `${i ? "L" : "M"}${x(v)},${y(Math.max(-1.5, Math.min(3, deriv ? a.df(v) : a.f(v))))}`).join("")} fill="none" stroke={a.color} strokeWidth={2.5} />
        ))}
        <line x1={x(x0)} x2={x(x0)} y1={0} y2={H} stroke={C.danger} strokeDasharray="3 3" />
      </svg>
      <div className="mt-2 flex flex-wrap gap-3 text-xs text-muted">
        {ACTS.filter((a) => on[a.key]).map((a) => <span key={a.key} className="flex items-center gap-1.5"><span className="h-2 w-4 rounded" style={{ background: a.color }} />{a.label}</span>)}
      </div>
    </VizFrame>
  );
}
