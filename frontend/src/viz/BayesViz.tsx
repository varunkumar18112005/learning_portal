import { useState } from "react";
import { C, Readout, Slider, VizFrame, fmt } from "./common";

export default function BayesViz() {
  const [prior, setPrior] = useState(0.01);
  const [sens, setSens] = useState(0.95);
  const [spec, setSpec] = useState(0.9);
  const N = 1000;
  const sick = Math.round(N * prior);
  const tp = Math.round(sick * sens);
  const fn = sick - tp;
  const healthy = N - sick;
  const fp = Math.round(healthy * (1 - spec));
  const tn = healthy - fp;
  const pPos = prior * sens + (1 - prior) * (1 - spec);
  const posterior = (prior * sens) / pPos;
  const cells: string[] = [];
  for (let i = 0; i < tp; i++) cells.push("tp");
  for (let i = 0; i < fn; i++) cells.push("fn");
  for (let i = 0; i < fp; i++) cells.push("fp");
  for (let i = 0; i < tn; i++) cells.push("tn");
  const color: Record<string, string> = { tp: C.danger, fn: "var(--chart-5)", fp: C.warning, tn: "var(--border-strong)" };

  return (
    <VizFrame
      title="Bayes' theorem with 1,000 people"
      subtitle="P(disease | positive) = P(positive | disease)·P(disease) / P(positive)"
      controls={
        <>
          <Slider label="Prior P(disease) — base rate" value={prior} min={0.001} max={0.5} step={0.001} onChange={setPrior} format={(v) => `${(v * 100).toFixed(1)}%`} />
          <Slider label="Sensitivity P(+ | disease)" value={sens} min={0.5} max={1} step={0.005} onChange={setSens} format={(v) => `${(v * 100).toFixed(1)}%`} />
          <Slider label="Specificity P(− | healthy)" value={spec} min={0.5} max={1} step={0.005} onChange={setSpec} format={(v) => `${(v * 100).toFixed(1)}%`} />
          <Readout
            items={[
              ["True positives", tp],
              ["False positives", fp],
              ["P(+)", fmt(pPos, 4)],
              ["Posterior P(disease | +)", `${fmt(posterior * 100, 1)}%`],
            ]}
          />
          <p className="text-xs text-muted">Of the {tp + fp} people who test positive, only {tp} are sick. With a rare condition, false positives from the large healthy group dominate — the base-rate fallacy.</p>
        </>
      }
      footer={
        <div className="flex flex-wrap gap-4">
          {[["tp", "Sick & positive"], ["fn", "Sick & negative"], ["fp", "Healthy & positive"], ["tn", "Healthy & negative"]].map(([k, l]) => (
            <span key={k} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: color[k] }} />{l}</span>
          ))}
        </div>
      }
    >
      <svg viewBox="0 0 500 200" className="w-full rounded-lg bg-bg-elev p-1">
        {cells.map((c, i) => (
          <rect key={i} x={(i % 50) * 10 + 1} y={Math.floor(i / 50) * 10 + 1} width={8} height={8} rx={1.5} fill={color[c]} />
        ))}
      </svg>
    </VizFrame>
  );
}
