import { useMemo, useState } from "react";
import { C, Readout, Slider, VizButton, VizFrame, fmt, gaussian, mulberry32 } from "./common";

export default function ROCViz() {
  const [sep, setSep] = useState(1.5);
  const [thr, setThr] = useState(0.5);
  const [posRate, setPosRate] = useState(0.3);
  const [seed, setSeed] = useState(1);
  const scores = useMemo(() => {
    const r = mulberry32(seed);
    return Array.from({ length: 400 }, () => {
      const y = r() < posRate ? 1 : 0;
      const z = gaussian(r) + (y ? sep / 2 : -sep / 2);
      return { y, s: 1 / (1 + Math.exp(-z)) };
    });
  }, [sep, posRate, seed]);
  const at = (t: number) => {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (const { y, s } of scores) {
      if (s >= t) { if (y) tp++; else fp++; } else { if (y) fn++; else tn++; }
    }
    return { tp, fp, tn, fn };
  };
  const roc = useMemo(() => {
    const ts = Array.from({ length: 101 }, (_, i) => 1 - i / 100);
    return ts.map((t) => { const m = at(t); return [m.fp / (m.fp + m.tn || 1), m.tp / (m.tp + m.fn || 1)] as [number, number]; });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scores]);
  let auc = 0;
  for (let i = 1; i < roc.length; i++) auc += (roc[i][0] - roc[i - 1][0]) * (roc[i][1] + roc[i - 1][1]) / 2;
  const m = at(thr);
  const precision = m.tp / (m.tp + m.fp || 1), recall = m.tp / (m.tp + m.fn || 1);
  const f1 = (2 * precision * recall) / (precision + recall || 1);
  const fpr = m.fp / (m.fp + m.tn || 1);
  const S = 240;
  const bins = 30;
  const hist = [0, 1].map((cls) => { const h = new Array(bins).fill(0); scores.filter((d) => d.y === cls).forEach((d) => h[Math.min(bins - 1, Math.floor(d.s * bins))]++); return h; });
  const hMax = Math.max(...hist.flat(), 1);

  return (
    <VizFrame
      title="Classification threshold, confusion matrix and ROC"
      subtitle="Model scores for 400 examples: negatives (blue) vs positives (amber)"
      controls={
        <>
          <Slider label="Decision threshold" value={thr} min={0.01} max={0.99} step={0.01} onChange={setThr} />
          <Slider label="Class separability (model quality)" value={sep} min={0} max={5} step={0.1} onChange={setSep} />
          <Slider label="Positive rate (imbalance)" value={posRate} min={0.02} max={0.5} step={0.01} onChange={setPosRate} />
          <VizButton onClick={() => setSeed((s) => s + 1)}>Resample</VizButton>
          <div className="grid grid-cols-2 gap-1 text-center text-xs">
            <div className="rounded bg-success-soft p-2"><div className="text-muted">TP</div><div className="font-mono text-base text-fg">{m.tp}</div></div>
            <div className="rounded bg-danger-soft p-2"><div className="text-muted">FN</div><div className="font-mono text-base text-fg">{m.fn}</div></div>
            <div className="rounded bg-danger-soft p-2"><div className="text-muted">FP</div><div className="font-mono text-base text-fg">{m.fp}</div></div>
            <div className="rounded bg-success-soft p-2"><div className="text-muted">TN</div><div className="font-mono text-base text-fg">{m.tn}</div></div>
          </div>
          <Readout items={[["Accuracy", fmt((m.tp + m.tn) / scores.length, 3)], ["Precision", fmt(precision, 3)], ["Recall (TPR)", fmt(recall, 3)], ["F1", fmt(f1, 3)], ["FPR", fmt(fpr, 3)], ["AUC", fmt(auc, 3)]]} />
        </>
      }
      footer="Raising the threshold trades recall for precision. The ROC curve traces (FPR, TPR) over all thresholds; AUC is the probability a random positive scores higher than a random negative."
    >
      <div className="grid gap-3 md:grid-cols-2">
        <svg viewBox="0 0 300 200" className="w-full rounded-lg bg-bg-elev">
          {hist.map((h, cls) => h.map((v, i) => <rect key={`${cls}-${i}`} x={i * 10} y={190 - (v / hMax) * 170} width={9} height={(v / hMax) * 170} fill={cls ? "#f59e0b" : "#6d8dff"} fillOpacity={0.6} />))}
          <line x1={thr * 300} x2={thr * 300} y1={5} y2={195} stroke={C.danger} strokeWidth={2} />
          <text x={thr * 300 + 4} y={16} fontSize={10} fill={C.danger}>threshold</text>
          <text x={4} y={198} fontSize={9} fill={C.text}>score 0</text>
          <text x={296} y={198} fontSize={9} fill={C.text} textAnchor="end">1</text>
        </svg>
        <svg viewBox={`-30 -10 ${S + 40} ${S + 40}`} className="w-full rounded-lg bg-bg-elev">
          <rect x={0} y={0} width={S} height={S} fill="none" stroke={C.axis} />
          <line x1={0} y1={S} x2={S} y2={0} stroke={C.grid} strokeDasharray="4 4" />
          <path d={roc.map(([x, y], i) => `${i ? "L" : "M"}${x * S},${S - y * S}`).join("")} fill={C.primary} fillOpacity={0.12} stroke={C.primary} strokeWidth={2.5} />
          <circle cx={fpr * S} cy={S - recall * S} r={6} fill={C.danger} />
          <text x={S / 2} y={S + 22} fontSize={10} textAnchor="middle" fill={C.text}>False positive rate</text>
          <text x={-18} y={S / 2} fontSize={10} textAnchor="middle" fill={C.text} transform={`rotate(-90 -18 ${S / 2})`}>True positive rate</text>
        </svg>
      </div>
    </VizFrame>
  );
}
