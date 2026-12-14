import { useMemo, useState } from "react";
import { Readout, Segmented, Slider, VizButton, VizFrame, fmt, mulberry32 } from "./common";
import { DecisionCanvas } from "./DecisionCanvas";
import { makeDataset } from "./datasets";
import { buildTree, predict } from "./tree";

export default function RandomForestViz() {
  const [kind, setKind] = useState<"moons" | "xor" | "circles">("moons");
  const [nTrees, setNTrees] = useState(15);
  const [depth, setDepth] = useState(6);
  const [view, setView] = useState<"forest" | number>("forest");
  const [seed, setSeed] = useState(2);
  const pts = useMemo(() => makeDataset(kind, 140, 11, 0.12), [kind]);
  const test = useMemo(() => makeDataset(kind, 300, 99, 0.12), [kind]);
  const trees = useMemo(() => {
    const r = mulberry32(seed);
    return Array.from({ length: nTrees }, () => {
      const boot = Array.from({ length: pts.length }, () => pts[Math.floor(r() * pts.length)]);
      return buildTree(boot, depth, 1, 0, r);
    });
  }, [pts, nTrees, depth, seed]);
  const single = useMemo(() => buildTree(pts, depth, 1), [pts, depth]);
  const forestProb = useMemo(() => (x: number, y: number) => trees.reduce((s, t) => s + (predict(t, x, y) > 0.5 ? 1 : 0), 0) / trees.length, [trees]);
  const prob = view === "forest" ? forestProb : (x: number, y: number) => predict(trees[Math.min(view, trees.length - 1)], x, y);
  const acc = (f: (x: number, y: number) => number) => test.filter((p) => (f(p.x, p.y) > 0.5 ? 1 : 0) === p.label).length / test.length;

  return (
    <VizFrame
      title="Random forest: bagging + random feature splits + majority vote"
      subtitle="Each tree sees a bootstrap sample and a random feature at each split"
      controls={
        <>
          <Segmented label="Dataset" value={kind} onChange={setKind} options={[{ value: "moons", label: "Moons" }, { value: "xor", label: "XOR" }, { value: "circles", label: "Circles" }]} />
          <Slider label="Number of trees" value={nTrees} min={1} max={40} step={1} onChange={(v) => { setNTrees(v); setView("forest"); }} />
          <Slider label="Max depth per tree" value={depth} min={1} max={10} step={1} onChange={setDepth} />
          <div>
            <div className="mb-1 text-xs text-muted">View</div>
            <div className="flex flex-wrap gap-1">
              <button onClick={() => setView("forest")} className={`rounded-md border px-2 py-1 text-xs cursor-pointer ${view === "forest" ? "border-primary bg-primary-soft text-primary" : "border-border text-muted"}`}>Ensemble vote</button>
              {trees.slice(0, 8).map((_, i) => (
                <button key={i} onClick={() => setView(i)} className={`rounded-md border px-2 py-1 text-xs cursor-pointer ${view === i ? "border-primary bg-primary-soft text-primary" : "border-border text-muted"}`}>T{i + 1}</button>
              ))}
            </div>
          </div>
          <VizButton onClick={() => setSeed((s) => s + 1)}>Re-sample forest</VizButton>
          <Readout items={[["Test acc: single deep tree", `${fmt(acc((x, y) => predict(single, x, y)) * 100, 1)}%`], ["Test acc: this view", `${fmt(acc(prob) * 100, 1)}%`], ["Test acc: forest", `${fmt(acc(forestProb) * 100, 1)}%`]]} />
          <p className="text-xs text-muted">Individual trees are noisy and overfit in different ways. Averaging their votes cancels much of that variance — the ensemble is smoother and usually more accurate on unseen data.</p>
        </>
      }
    >
      <DecisionCanvas prob={prob} points={pts} res={70} />
    </VizFrame>
  );
}
