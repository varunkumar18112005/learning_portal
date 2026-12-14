import { Pause, Play, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Readout, Segmented, Slider, Toggle, VizButton, VizFrame, fmt } from "./common";
import { DecisionCanvas } from "./DecisionCanvas";
import { makeDataset } from "./datasets";

const sig = (z: number) => 1 / (1 + Math.exp(-z));

export default function LogisticViz() {
  const [kind, setKind] = useState<"blobs" | "moons" | "circles" | "xor">("blobs");
  const [poly, setPoly] = useState(false);
  const [lr, setLr] = useState(1);
  const [l2, setL2] = useState(0);
  const pts = useMemo(() => makeDataset(kind, 140, 3), [kind]);
  const feats = useCallback((x: number, y: number) => {
    const a = (x - 0.5) * 2, b = (y - 0.5) * 2;
    return poly ? [1, a, b, a * a, b * b, a * b] : [1, a, b];
  }, [poly]);
  const [w, setW] = useState<number[]>([0, 0, 0]);
  const [epoch, setEpoch] = useState(0);
  const [losses, setLosses] = useState<number[]>([]);
  const [running, setRunning] = useState(false);
  const wRef = useRef(w);
  wRef.current = w;

  const reset = useCallback(() => {
    setW(new Array(poly ? 6 : 3).fill(0));
    setEpoch(0);
    setLosses([]);
    setRunning(false);
  }, [poly]);
  useEffect(reset, [reset, kind]);

  const step = useCallback(() => {
    const cur = wRef.current;
    const g = new Array(cur.length).fill(0);
    let loss = 0;
    for (const p of pts) {
      const f = feats(p.x, p.y);
      const z = f.reduce((s, v, i) => s + v * cur[i], 0);
      const q = sig(z);
      loss += -(p.label * Math.log(q + 1e-12) + (1 - p.label) * Math.log(1 - q + 1e-12));
      for (let i = 0; i < f.length; i++) g[i] += (q - p.label) * f[i];
    }
    const n = pts.length;
    const next = cur.map((wi, i) => wi - lr * (g[i] / n + (i > 0 ? l2 * wi : 0)));
    setW(next);
    setEpoch((e) => e + 1);
    setLosses((ls) => [...ls.slice(-199), loss / n]);
  }, [pts, feats, lr, l2]);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(step, 40);
    return () => clearInterval(id);
  }, [running, step]);

  const prob = useMemo(() => (x: number, y: number) => sig(feats(x, y).reduce((s, v, i) => s + v * (w[i] ?? 0), 0)), [w, feats]);
  const acc = pts.filter((p) => (prob(p.x, p.y) > 0.5 ? 1 : 0) === p.label).length / pts.length;
  const maxL = Math.max(0.75, ...losses);

  return (
    <VizFrame
      title="Logistic regression trained by gradient descent"
      subtitle="p(y=1 | x) = σ(wᵀx + b). Shading = predicted probability, white line = boundary p = 0.5"
      controls={
        <>
          <Segmented label="Dataset" value={kind} onChange={setKind} options={[{ value: "blobs", label: "Blobs" }, { value: "moons", label: "Moons" }, { value: "circles", label: "Circles" }, { value: "xor", label: "XOR" }]} />
          <Toggle label="Add polynomial features (x², y², xy)" checked={poly} onChange={setPoly} />
          <Slider label="Learning rate" value={lr} min={0.05} max={5} step={0.05} onChange={setLr} />
          <Slider label="L2 regularisation λ" value={l2} min={0} max={0.2} step={0.005} onChange={setL2} />
          <div className="flex gap-2">
            <VizButton primary onClick={() => setRunning((r) => !r)}>{running ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}{running ? "Pause" : "Train"}</VizButton>
            <VizButton onClick={step}>1 epoch</VizButton>
            <VizButton onClick={reset}><RotateCcw className="h-3.5 w-3.5" /></VizButton>
          </div>
          <Readout items={[["Epoch", epoch], ["Log-loss", losses.length ? fmt(losses[losses.length - 1], 4) : "—"], ["Accuracy", `${fmt(acc * 100, 1)}%`], ["Weights", w.map((v) => fmt(v, 2)).join(", ")]]} />
          <svg viewBox="0 0 200 60" className="w-full rounded bg-surface-2">
            <path d={losses.map((l, i) => `${i ? "L" : "M"}${(i / Math.max(1, losses.length - 1)) * 200},${58 - (l / maxL) * 54}`).join("")} fill="none" stroke="var(--danger)" strokeWidth={1.5} />
            <text x={4} y={10} fontSize={8} fill="var(--fg-muted)">loss</text>
          </svg>
        </>
      }
      footer={kind !== "blobs" && !poly ? "A linear model can only draw a straight boundary. Turn on polynomial features to separate curved classes — that is feature engineering." : "Gradient of log-loss: ∂L/∂w = (1/n) Σ (σ(wᵀxᵢ) − yᵢ) xᵢ — prediction error times input."}
    >
      <DecisionCanvas prob={epoch ? prob : null} points={pts} />
    </VizFrame>
  );
}
