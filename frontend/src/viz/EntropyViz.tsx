import { useState } from "react";
import { C, Readout, Slider, VizFrame, fmt } from "./common";

const LABELS = ["cat", "dog", "bird", "fish"];
const norm = (v: number[]) => {
  const s = v.reduce((a, b) => a + b, 0) || 1;
  return v.map((x) => x / s);
};

export default function EntropyViz() {
  const [pRaw, setPRaw] = useState([1, 0, 0, 0]);
  const [qRaw, setQRaw] = useState([0.6, 0.2, 0.1, 0.1]);
  const p = norm(pRaw), q = norm(qRaw);
  const eps = 1e-12;
  const H = -p.reduce((s, pi) => s + (pi > 0 ? pi * Math.log2(pi) : 0), 0);
  const CE = -p.reduce((s, pi, i) => s + (pi > 0 ? pi * Math.log2(q[i] + eps) : 0), 0);
  const KL = CE - H;
  const ceNat = -p.reduce((s, pi, i) => s + (pi > 0 ? pi * Math.log(q[i] + eps) : 0), 0);
  const W = 460, BH = 140;
  const bar = (vals: number[], color: string, y0: number, title: string) => (
    <g>
      <text x={8} y={y0 - 6} fontSize={11} fill={C.fg}>{title}</text>
      {vals.map((v, i) => (
        <g key={i}>
          <rect x={20 + i * 110} y={y0 + BH * (1 - v)} width={80} height={BH * v} rx={3} fill={color} />
          <text x={60 + i * 110} y={y0 + BH + 14} fontSize={10} textAnchor="middle" fill={C.text}>{LABELS[i]}</text>
          <text x={60 + i * 110} y={y0 + BH * (1 - v) - 4} fontSize={10} textAnchor="middle" fill={C.fg}>{v.toFixed(2)}</text>
        </g>
      ))}
    </g>
  );

  return (
    <VizFrame
      title="Entropy, cross-entropy and KL divergence"
      subtitle="p = true distribution (label), q = model's predicted distribution"
      controls={
        <>
          <div className="text-xs font-medium text-fg">True p (weights, normalised)</div>
          {pRaw.map((v, i) => <Slider key={`p${i}`} label={`p: ${LABELS[i]}`} value={v} min={0} max={1} step={0.01} onChange={(nv) => setPRaw(pRaw.map((x, j) => (j === i ? nv : x)))} />)}
          <div className="text-xs font-medium text-fg">Predicted q</div>
          {qRaw.map((v, i) => <Slider key={`q${i}`} label={`q: ${LABELS[i]}`} value={v} min={0.001} max={1} step={0.01} onChange={(nv) => setQRaw(qRaw.map((x, j) => (j === i ? nv : x)))} />)}
          <Readout items={[["H(p) bits", fmt(H)], ["H(p, q) bits", fmt(CE)], ["KL(p‖q) bits", fmt(KL)], ["CE loss (nats)", fmt(ceNat)]]} />
          <p className="text-xs text-muted">H(p,q) = H(p) + KL(p‖q). With a one-hot label H(p) = 0, so cross-entropy loss is −log q(true class).</p>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${2 * BH + 80}`} className="w-full rounded-lg bg-bg-elev">
        {bar(p, C.success, 22, "p (true)")}
        {bar(q, C.primary, BH + 62, "q (predicted)")}
      </svg>
    </VizFrame>
  );
}
