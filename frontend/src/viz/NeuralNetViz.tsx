import { Pause, Play, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Readout, Segmented, Slider, VizButton, VizFrame, fmt, mulberry32 } from "./common";
import { DecisionCanvas } from "./DecisionCanvas";
import { makeDataset, type Pt } from "./datasets";

type Act = "tanh" | "relu" | "sigmoid";
const ACT: Record<Act, { f: (z: number) => number; df: (z: number, a: number) => number }> = {
  tanh: { f: Math.tanh, df: (_z, a) => 1 - a * a },
  relu: { f: (z) => Math.max(0, z), df: (z) => (z > 0 ? 1 : 0) },
  sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), df: (_z, a) => a * (1 - a) },
};
const sig = (z: number) => 1 / (1 + Math.exp(-z));

interface Net { W1: number[][]; b1: number[]; W2: number[]; b2: number }

function initNet(H: number, seed: number): Net {
  const r = mulberry32(seed);
  const s = Math.sqrt(2 / 2);
  return { W1: Array.from({ length: H }, () => [(r() * 2 - 1) * s, (r() * 2 - 1) * s]), b1: new Array(H).fill(0), W2: Array.from({ length: H }, () => (r() * 2 - 1) * Math.sqrt(1 / H)), b2: 0 };
}

function forward(net: Net, x: [number, number], act: Act) {
  const z1 = net.W1.map((w, j) => w[0] * x[0] + w[1] * x[1] + net.b1[j]);
  const a1 = z1.map(ACT[act].f);
  const z2 = a1.reduce((s, a, j) => s + a * net.W2[j], net.b2);
  const out = sig(z2);
  return { z1, a1, z2, out };
}

function backward(net: Net, x: [number, number], y: number, act: Act) {
  const f = forward(net, x, act);
  const dz2 = f.out - y; // dL/dz2 for sigmoid + BCE
  const dW2 = f.a1.map((a) => dz2 * a);
  const da1 = net.W2.map((w) => dz2 * w);
  const dz1 = da1.map((d, j) => d * ACT[act].df(f.z1[j], f.a1[j]));
  const dW1 = dz1.map((d) => [d * x[0], d * x[1]]);
  const loss = -(y * Math.log(f.out + 1e-12) + (1 - y) * Math.log(1 - f.out + 1e-12));
  return { ...f, dz2, dW2, db2: dz2, dz1, dW1, db1: dz1, loss };
}

const toX = (p: Pt): [number, number] => [(p.x - 0.5) * 4, (p.y - 0.5) * 4];

export default function NeuralNetViz() {
  const [kind, setKind] = useState<"xor" | "moons" | "circles">("xor");
  const [H, setH] = useState(4);
  const [act, setAct] = useState<Act>("tanh");
  const [lr, setLr] = useState(0.5);
  const [seed, setSeed] = useState(3);
  const [net, setNet] = useState<Net>(() => initNet(4, 3));
  const [epoch, setEpoch] = useState(0);
  const [losses, setLosses] = useState<number[]>([]);
  const [running, setRunning] = useState(false);
  const [sample, setSample] = useState(0);
  const [view, setView] = useState<"forward" | "backward">("forward");
  const pts = useMemo(() => makeDataset(kind, 120, 21, 0.06), [kind]);
  const netRef = useRef(net);
  netRef.current = net;

  const reset = useCallback(() => {
    setNet(initNet(H, seed));
    setEpoch(0);
    setLosses([]);
    setRunning(false);
  }, [H, seed]);
  useEffect(reset, [reset, kind, act]);

  const trainStep = useCallback(() => {
    const n = netRef.current;
    const g: Net = { W1: n.W1.map(() => [0, 0]), b1: n.b1.map(() => 0), W2: n.W2.map(() => 0), b2: 0 };
    let loss = 0;
    for (const p of pts) {
      const b = backward(n, toX(p), p.label, act);
      loss += b.loss;
      b.dW1.forEach((d, j) => { g.W1[j][0] += d[0]; g.W1[j][1] += d[1]; g.b1[j] += b.db1[j]; g.W2[j] += b.dW2[j]; });
      g.b2 += b.db2;
    }
    const m = pts.length;
    setNet({ W1: n.W1.map((w, j) => [w[0] - (lr * g.W1[j][0]) / m, w[1] - (lr * g.W1[j][1]) / m]), b1: n.b1.map((b, j) => b - (lr * g.b1[j]) / m), W2: n.W2.map((w, j) => w - (lr * g.W2[j]) / m), b2: n.b2 - (lr * g.b2) / m });
    setEpoch((e) => e + 1);
    setLosses((l) => [...l.slice(-299), loss / m]);
  }, [pts, act, lr]);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => { for (let i = 0; i < 5; i++) trainStep(); }, 30);
    return () => clearInterval(id);
  }, [running, trainStep]);

  const prob = useMemo(() => (x: number, y: number) => forward(net, [(x - 0.5) * 4, (y - 0.5) * 4], act).out, [net, act]);
  const p = pts[sample % pts.length];
  const bp = backward(net, toX(p), p.label, act);
  const acc = pts.filter((q) => (prob(q.x, q.y) > 0.5 ? 1 : 0) === q.label).length / pts.length;

  // Diagram layout
  const Wd = 520, Hd = 300;
  const inY = [110, 190], hidY = Array.from({ length: H }, (_, j) => 40 + (j * 220) / Math.max(1, H - 1)), outY = 150;
  const X0 = 70, X1 = 260, X2 = 450;
  const maxW = Math.max(1, ...net.W1.flat().map(Math.abs), ...net.W2.map(Math.abs));
  const edge = (w: number, grad: number) => {
    const showGrad = view === "backward";
    const mag = showGrad ? Math.min(1, Math.abs(grad) * 8) : Math.abs(w) / maxW;
    const color = showGrad ? "var(--accent)" : w >= 0 ? "var(--primary)" : "var(--danger)";
    return { stroke: color, strokeWidth: 0.6 + mag * 5, strokeOpacity: 0.25 + mag * 0.7 };
  };
  const nodeFill = (a: number) => `rgba(109,141,255,${0.15 + Math.min(1, Math.abs(a)) * 0.75})`;

  return (
    <VizFrame
      title="Neural network: forward pass, backpropagation and weight updates"
      subtitle={`2 inputs → ${H} hidden (${act}) → 1 output (sigmoid), binary cross-entropy loss`}
      controls={
        <>
          <Segmented label="Dataset" value={kind} onChange={setKind} options={[{ value: "xor", label: "XOR" }, { value: "moons", label: "Moons" }, { value: "circles", label: "Circles" }]} />
          <Slider label="Hidden neurons" value={H} min={1} max={8} step={1} onChange={setH} />
          <Segmented label="Hidden activation" value={act} onChange={setAct} options={[{ value: "tanh", label: "tanh" }, { value: "relu", label: "ReLU" }, { value: "sigmoid", label: "sigmoid" }]} />
          <Slider label="Learning rate" value={lr} min={0.01} max={3} step={0.01} onChange={setLr} />
          <div className="flex flex-wrap gap-2">
            <VizButton primary onClick={() => setRunning((r) => !r)}>{running ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}{running ? "Pause" : "Train"}</VizButton>
            <VizButton onClick={trainStep}>1 update</VizButton>
            <VizButton onClick={() => { setSeed((s) => s + 1); }}><RotateCcw className="h-3.5 w-3.5" /> Re-init</VizButton>
          </div>
          <Readout items={[["Epoch", epoch], ["Loss", losses.length ? fmt(losses[losses.length - 1], 4) : "—"], ["Accuracy", `${fmt(acc * 100, 1)}%`]]} />
          <DecisionCanvas prob={prob} points={pts} size={240} res={50} />
        </>
      }
      footer={
        <div className="grid gap-3 font-mono text-[11px] md:grid-cols-2">
          <div>
            <div className="mb-1 font-sans text-xs font-medium text-fg">Forward pass for sample #{sample % pts.length} (x = [{fmt(toX(p)[0], 2)}, {fmt(toX(p)[1], 2)}], y = {p.label})</div>
            {bp.z1.map((z, j) => <div key={j}>h{j + 1}: z = {fmt(z, 3)} → a = {act}(z) = {fmt(bp.a1[j], 3)}</div>)}
            <div>out: z = Σ wⱼaⱼ + b = {fmt(bp.z2, 3)} → ŷ = σ(z) = {fmt(bp.out, 4)}</div>
            <div>loss = −[y log ŷ + (1−y) log(1−ŷ)] = {fmt(bp.loss, 4)}</div>
          </div>
          <div>
            <div className="mb-1 font-sans text-xs font-medium text-fg">Backward pass (chain rule)</div>
            <div>∂L/∂z_out = ŷ − y = {fmt(bp.dz2, 4)}</div>
            {bp.dz1.map((d, j) => <div key={j}>∂L/∂z_h{j + 1} = (∂L/∂z_out · w{j + 1}) · {act}′ = {fmt(d, 4)}; ∂L/∂w{j + 1} = {fmt(bp.dW2[j], 4)}</div>)}
            <div className="mt-1 font-sans text-muted">Update: w ← w − η·∂L/∂w (averaged over all {pts.length} samples).</div>
          </div>
        </div>
      }
    >
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <Segmented value={view} onChange={setView} options={[{ value: "forward", label: "Weights & activations" }, { value: "backward", label: "Gradient flow" }]} />
        <VizButton onClick={() => setSample((s) => s + 1)}>Next sample</VizButton>
      </div>
      <svg viewBox={`0 0 ${Wd} ${Hd}`} className="w-full rounded-lg bg-bg-elev">
        {net.W1.map((w, j) => [0, 1].map((i) => <line key={`a${i}${j}`} x1={X0} y1={inY[i]} x2={X1} y2={hidY[j]} {...edge(w[i], bp.dW1[j][i])} />))}
        {net.W2.map((w, j) => <line key={`b${j}`} x1={X1} y1={hidY[j]} x2={X2} y2={outY} {...edge(w, bp.dW2[j])} />)}
        {[0, 1].map((i) => (
          <g key={`in${i}`}>
            <circle cx={X0} cy={inY[i]} r={20} fill={nodeFill(toX(p)[i] / 2)} stroke="var(--border-strong)" />
            <text x={X0} y={inY[i] + 4} fontSize={11} textAnchor="middle" fill="var(--fg)">x{i + 1}={fmt(toX(p)[i], 1)}</text>
          </g>
        ))}
        {hidY.map((yy, j) => (
          <g key={`h${j}`}>
            <circle cx={X1} cy={yy} r={20} fill={view === "backward" ? `rgba(167,139,250,${0.15 + Math.min(1, Math.abs(bp.dz1[j]) * 6) * 0.75})` : nodeFill(bp.a1[j])} stroke="var(--border-strong)" />
            <text x={X1} y={yy + 4} fontSize={10} textAnchor="middle" fill="var(--fg)">{view === "backward" ? fmt(bp.dz1[j], 2) : fmt(bp.a1[j], 2)}</text>
            <text x={X1 + 26} y={yy - 12} fontSize={8.5} fill="var(--fg-subtle)">b={fmt(net.b1[j], 2)}</text>
          </g>
        ))}
        <circle cx={X2} cy={outY} r={24} fill={view === "backward" ? "rgba(167,139,250,0.6)" : nodeFill(bp.out)} stroke="var(--border-strong)" />
        <text x={X2} y={outY + 4} fontSize={11} textAnchor="middle" fill="var(--fg)">{view === "backward" ? fmt(bp.dz2, 2) : `ŷ=${fmt(bp.out, 2)}`}</text>
        <text x={X0} y={Hd - 8} fontSize={10} textAnchor="middle" fill="var(--fg-muted)">Input</text>
        <text x={X1} y={Hd - 8} fontSize={10} textAnchor="middle" fill="var(--fg-muted)">Hidden</text>
        <text x={X2} y={Hd - 8} fontSize={10} textAnchor="middle" fill="var(--fg-muted)">Output</text>
      </svg>
      <p className="mt-2 text-xs text-muted">{view === "forward" ? "Edge thickness = |weight| (blue positive, red negative). Node shade = activation for the current sample." : "Edge thickness = |∂L/∂w| for this sample; node values = ∂L/∂z. Gradients flow right-to-left."}</p>
    </VizFrame>
  );
}
