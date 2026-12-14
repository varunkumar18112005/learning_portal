import { useMemo, useState } from "react";
import { C, Readout, Slider, VizButton, VizFrame, fmt, gaussian, mulberry32 } from "./common";

type P = [number, number];

export default function KMeansViz() {
  const [k, setK] = useState(3);
  const [trueK, setTrueK] = useState(4);
  const [seed, setSeed] = useState(1);
  const data = useMemo(() => {
    const r = mulberry32(seed * 31 + trueK);
    const centers = Array.from({ length: trueK }, () => [0.15 + r() * 0.7, 0.15 + r() * 0.7] as P);
    return Array.from({ length: 160 }, (_, i) => { const c = centers[i % trueK]; return [c[0] + gaussian(r) * 0.06, c[1] + gaussian(r) * 0.06] as P; });
  }, [seed, trueK]);
  const init = useMemo(() => {
    const r = mulberry32(seed + 1000 + k);
    return Array.from({ length: k }, () => data[Math.floor(r() * data.length)]);
  }, [data, k, seed]);
  const [state, setState] = useState<{ cents: P[]; assign: number[] | null; iter: number; phase: "assign" | "update" }>({ cents: init, assign: null, iter: 0, phase: "assign" });
  const [lastInit, setLastInit] = useState(init);
  if (lastInit !== init) {
    setLastInit(init);
    setState({ cents: init, assign: null, iter: 0, phase: "assign" });
  }

  const assignStep = (cents: P[]) => data.map((p) => { let b = 0, bd = Infinity; cents.forEach((c, j) => { const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2; if (d < bd) { bd = d; b = j; } }); return b; });
  const updateStep = (assign: number[], cents: P[]) => cents.map((c, j) => { const mem = data.filter((_, i) => assign[i] === j); return mem.length ? [mem.reduce((s, p) => s + p[0], 0) / mem.length, mem.reduce((s, p) => s + p[1], 0) / mem.length] as P : c; });
  const step = () => setState((s) => (s.phase === "assign" ? { ...s, assign: assignStep(s.cents), phase: "update" } : { ...s, cents: updateStep(s.assign!, s.cents), iter: s.iter + 1, phase: "assign" }));
  const runToEnd = () => setState((s) => {
    let cents = s.cents, assign = assignStep(cents), it = s.iter;
    for (let t = 0; t < 50; t++) {
      const nc = updateStep(assign, cents);
      const moved = nc.some((c, j) => Math.hypot(c[0] - cents[j][0], c[1] - cents[j][1]) > 1e-6);
      cents = nc;
      it++;
      assign = assignStep(cents);
      if (!moved) break;
    }
    return { cents, assign, iter: it, phase: "assign" };
  });
  const inertia = state.assign ? data.reduce((s, p, i) => s + (p[0] - state.cents[state.assign![i]][0]) ** 2 + (p[1] - state.cents[state.assign![i]][1]) ** 2, 0) : NaN;
  const S = 380;

  return (
    <VizFrame
      title="K-Means clustering (Lloyd's algorithm)"
      subtitle={state.phase === "assign" ? "Next: assign every point to its nearest centroid" : "Next: move each centroid to the mean of its points"}
      controls={
        <>
          <Slider label="k (clusters to find)" value={k} min={1} max={8} step={1} onChange={setK} />
          <Slider label="True number of blobs" value={trueK} min={1} max={8} step={1} onChange={setTrueK} />
          <div className="flex flex-wrap gap-2">
            <VizButton primary onClick={step}>{state.phase === "assign" ? "Assign step" : "Update step"}</VizButton>
            <VizButton onClick={runToEnd}>Run to convergence</VizButton>
            <VizButton onClick={() => setSeed((s) => s + 1)}>New data / init</VizButton>
          </div>
          <Readout items={[["Iteration", state.iter], ["Inertia (WCSS)", Number.isNaN(inertia) ? "—" : fmt(inertia, 4)]]} />
          <p className="text-xs text-muted">Each step can only lower the within-cluster sum of squares, so K-Means always converges — but possibly to a poor local optimum. Try several seeds (k-means++ initialisation reduces this).</p>
        </>
      }
    >
      <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-[420px] rounded-lg bg-bg-elev">
        {data.map((p, i) => <circle key={i} cx={p[0] * S} cy={(1 - p[1]) * S} r={3.6} fill={state.assign ? C.c[state.assign[i] % 6] : "var(--fg-subtle)"} fillOpacity={0.85} />)}
        {state.cents.map((c, j) => (
          <g key={j} style={{ transition: "transform 0.4s" }} transform={`translate(${c[0] * S},${(1 - c[1]) * S})`}>
            <circle r={10} fill={C.c[j % 6]} stroke="var(--fg)" strokeWidth={2.5} />
            <path d="M-4,-4 L4,4 M4,-4 L-4,4" stroke="var(--bg)" strokeWidth={2} />
          </g>
        ))}
      </svg>
    </VizFrame>
  );
}
