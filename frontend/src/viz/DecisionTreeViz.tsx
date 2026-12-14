import { useCallback, useMemo, useState } from "react";
import { Readout, Segmented, Slider, VizFrame, fmt } from "./common";
import { DecisionCanvas } from "./DecisionCanvas";
import { makeDataset } from "./datasets";
import { buildTree, countLeaves, pathTo, predict, type TreeNode } from "./tree";

function TreeDiagram({ node, highlight }: { node: TreeNode; highlight: Set<TreeNode> }) {
  // Lay out up to depth 4 for readability.
  const items: { n: TreeNode; x: number; y: number; px?: number; py?: number }[] = [];
  const walk = (n: TreeNode, x: number, y: number, spread: number, px?: number, py?: number) => {
    items.push({ n, x, y, px, py });
    if (!n.leaf && n.depth < 4) {
      walk(n.left!, x - spread, y + 62, spread / 2, x, y);
      walk(n.right!, x + spread, y + 62, spread / 2, x, y);
    }
  };
  walk(node, 300, 24, 150);
  return (
    <svg viewBox="0 0 600 300" className="w-full rounded-lg bg-bg-elev">
      {items.map(({ n, x, y, px, py }, i) => px !== undefined && <line key={`l${i}`} x1={px} y1={py! + 14} x2={x} y2={y - 14} stroke={highlight.has(n) ? "var(--danger)" : "var(--border-strong)"} strokeWidth={highlight.has(n) ? 2.5 : 1} />)}
      {items.map(({ n, x, y }, i) => (
        <g key={i}>
          <rect x={x - 46} y={y - 15} width={92} height={30} rx={6} fill={n.leaf ? (n.p1 > 0.5 ? "rgba(245,158,11,0.25)" : "rgba(109,141,255,0.25)") : "var(--surface-2)"} stroke={highlight.has(n) ? "var(--danger)" : "var(--border-strong)"} />
          <text x={x} y={y - 2} fontSize={9.5} textAnchor="middle" fill="var(--fg)">{n.leaf || n.depth >= 4 ? `leaf p₁=${n.p1.toFixed(2)}` : `${n.feature} ≤ ${n.threshold!.toFixed(2)}`}</text>
          <text x={x} y={y + 10} fontSize={8.5} textAnchor="middle" fill="var(--fg-muted)">n={n.n} gini={n.gini.toFixed(2)}</text>
        </g>
      ))}
    </svg>
  );
}

export default function DecisionTreeViz() {
  const [kind, setKind] = useState<"blobs" | "moons" | "xor" | "circles">("moons");
  const [depth, setDepth] = useState(3);
  const [minLeaf, setMinLeaf] = useState(2);
  const [q, setQ] = useState({ x: 0.4, y: 0.6 });
  const pts = useMemo(() => makeDataset(kind, 120, 8, 0.09), [kind]);
  const tree = useMemo(() => buildTree(pts, depth, minLeaf), [pts, depth, minLeaf]);
  const prob = useMemo(() => (x: number, y: number) => predict(tree, x, y), [tree]);
  const path = pathTo(tree, q.x, q.y);
  const highlight = new Set(path);
  const acc = pts.filter((p) => (prob(p.x, p.y) > 0.5 ? 1 : 0) === p.label).length / pts.length;
  const extra = useCallback((ctx: CanvasRenderingContext2D, S: number) => {
    ctx.fillStyle = "#ff5d73";
    ctx.beginPath();
    ctx.arc(q.x * S, (1 - q.y) * S, 7, 0, Math.PI * 2);
    ctx.fill();
  }, [q]);

  return (
    <VizFrame
      title="Decision tree (CART, Gini impurity)"
      subtitle="Click the plot to trace a point's decision path"
      controls={
        <>
          <Segmented label="Dataset" value={kind} onChange={setKind} options={[{ value: "blobs", label: "Blobs" }, { value: "moons", label: "Moons" }, { value: "xor", label: "XOR" }, { value: "circles", label: "Circles" }]} />
          <Slider label="Max depth" value={depth} min={1} max={10} step={1} onChange={setDepth} />
          <Slider label="Min samples per leaf" value={minLeaf} min={1} max={20} step={1} onChange={setMinLeaf} />
          <Readout items={[["Leaves", countLeaves(tree)], ["Training accuracy", `${fmt(acc * 100, 1)}%`], ["Root split", tree.leaf ? "—" : `${tree.feature} ≤ ${tree.threshold!.toFixed(2)}`], ["Root gain", tree.gain ? fmt(tree.gain, 3) : "—"], ["Query → p(class 1)", fmt(prob(q.x, q.y), 2)]]} />
          <p className="text-xs text-muted">Each split picks the feature and threshold that most reduce weighted Gini impurity. Deep trees reach 100% training accuracy by carving tiny boxes — classic overfitting.</p>
        </>
      }
      footer={<div><div className="mb-2 text-fg">Decision path for the red point (first 4 levels):</div><TreeDiagram node={tree} highlight={highlight} /></div>}
    >
      <DecisionCanvas prob={prob} points={pts} extra={extra} onClick={(x, y) => setQ({ x, y })} />
    </VizFrame>
  );
}
