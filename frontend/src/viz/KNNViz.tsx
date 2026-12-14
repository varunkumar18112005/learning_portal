import { useCallback, useMemo, useState } from "react";
import { Readout, Segmented, Slider, Toggle, VizFrame } from "./common";
import { DecisionCanvas } from "./DecisionCanvas";
import { CLASS_COLORS, makeDataset } from "./datasets";

export default function KNNViz() {
  const [kind, setKind] = useState<"blobs" | "moons" | "xor">("moons");
  const [k, setK] = useState(5);
  const [metric, setMetric] = useState<"euclidean" | "manhattan">("euclidean");
  const [showField, setShowField] = useState(true);
  const [q, setQ] = useState({ x: 0.5, y: 0.5 });
  const pts = useMemo(() => makeDataset(kind, 90, 5, 0.1), [kind]);
  const dist = useCallback((ax: number, ay: number, bx: number, by: number) => (metric === "euclidean" ? Math.hypot(ax - bx, ay - by) : Math.abs(ax - bx) + Math.abs(ay - by)), [metric]);
  const neighbours = useCallback((x: number, y: number) => pts.map((p) => ({ p, d: dist(x, y, p.x, p.y) })).sort((a, b) => a.d - b.d).slice(0, k), [pts, k, dist]);
  const prob = useMemo(() => (x: number, y: number) => neighbours(x, y).filter((n) => n.p.label === 1).length / k, [neighbours, k]);
  const nb = neighbours(q.x, q.y);
  const votes1 = nb.filter((n) => n.p.label === 1).length;
  const extra = useCallback((ctx: CanvasRenderingContext2D, S: number) => {
    for (const n of nb) {
      ctx.strokeStyle = CLASS_COLORS[n.p.label];
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(q.x * S, (1 - q.y) * S);
      ctx.lineTo(n.p.x * S, (1 - n.p.y) * S);
      ctx.stroke();
    }
    const r = nb[nb.length - 1].d * S;
    ctx.strokeStyle = "rgba(255,255,255,0.6)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    if (metric === "euclidean") ctx.arc(q.x * S, (1 - q.y) * S, r, 0, Math.PI * 2);
    else { ctx.moveTo(q.x * S, (1 - q.y) * S - r); ctx.lineTo(q.x * S + r, (1 - q.y) * S); ctx.lineTo(q.x * S, (1 - q.y) * S + r); ctx.lineTo(q.x * S - r, (1 - q.y) * S); ctx.closePath(); }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#ff5d73";
    ctx.beginPath();
    ctx.arc(q.x * S, (1 - q.y) * S, 7, 0, Math.PI * 2);
    ctx.fill();
  }, [nb, q, metric]);

  return (
    <VizFrame
      title="k-Nearest Neighbours"
      subtitle="Click anywhere to move the query point (red)"
      controls={
        <>
          <Segmented label="Dataset" value={kind} onChange={setKind} options={[{ value: "blobs", label: "Blobs" }, { value: "moons", label: "Moons" }, { value: "xor", label: "XOR" }]} />
          <Slider label="k (neighbours)" value={k} min={1} max={45} step={2} onChange={setK} />
          <Segmented label="Distance" value={metric} onChange={setMetric} options={[{ value: "euclidean", label: "Euclidean" }, { value: "manhattan", label: "Manhattan" }]} />
          <Toggle label="Show decision regions" checked={showField} onChange={setShowField} />
          <Readout items={[["Votes class 0 (blue)", k - votes1], ["Votes class 1 (amber)", votes1], ["Prediction", votes1 * 2 > k ? "class 1" : "class 0"], ["Confidence", `${Math.round((Math.max(votes1, k - votes1) / k) * 100)}%`]]} />
          <p className="text-xs text-muted">k = 1 gives a jagged boundary that memorises noise (high variance). Large k smooths it until it underfits (high bias).</p>
        </>
      }
    >
      <DecisionCanvas prob={showField ? prob : null} points={pts} extra={extra} onClick={(x, y) => setQ({ x, y })} res={60} />
    </VizFrame>
  );
}
