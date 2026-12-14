import { useMemo, useState } from "react";
import { C, Readout, Segmented, Slider, VizButton, VizFrame, fmt, gaussian, linScale, mulberry32 } from "./common";

const Z: Record<string, number> = { "90": 1.645, "95": 1.96, "99": 2.576 };

export default function ConfidenceIntervals() {
  const [n, setN] = useState(25);
  const [level, setLevel] = useState("95");
  const [seed, setSeed] = useState(1);
  const trueMean = 50, sigma = 10, M = 40;
  const samples = useMemo(() => {
    const r = mulberry32(seed * 977 + n);
    return Array.from({ length: M }, () => {
      const xs = Array.from({ length: n }, () => trueMean + sigma * gaussian(r));
      const m = xs.reduce((a, b) => a + b, 0) / n;
      const s = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
      return { m, s };
    });
  }, [n, seed]);
  const z = Z[level];
  const covered = samples.filter(({ m, s }) => Math.abs(m - trueMean) <= (z * s) / Math.sqrt(n)).length;
  const W = 480, H = 320;
  const x = linScale(35, 65, 20, W - 20);

  return (
    <VizFrame
      title="Sampling and confidence intervals"
      subtitle={`Population mean μ = ${trueMean}, σ = ${sigma}. Each row is one sample of size n.`}
      controls={
        <>
          <Slider label="Sample size n" value={n} min={3} max={200} step={1} onChange={setN} />
          <Segmented label="Confidence level" value={level} onChange={setLevel} options={[{ value: "90", label: "90%" }, { value: "95", label: "95%" }, { value: "99", label: "99%" }]} />
          <VizButton primary onClick={() => setSeed((s) => s + 1)}>Draw 40 new samples</VizButton>
          <Readout
            items={[
              ["Intervals covering μ", `${covered} / ${M}`],
              ["Coverage", `${fmt((100 * covered) / M, 0)}%`],
              ["Standard error σ/√n", fmt(sigma / Math.sqrt(n), 2)],
              ["Typical half-width", fmt((z * sigma) / Math.sqrt(n), 2)],
            ]}
          />
          <p className="text-xs text-muted">A {level}% CI method captures μ in about {level}% of repeated samples. Larger n → narrower intervals (width ∝ 1/√n). Red intervals miss μ.</p>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg bg-bg-elev">
        {[35, 40, 45, 50, 55, 60, 65].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={0} y2={H - 16} stroke={C.grid} strokeWidth={0.5} />
            <text x={x(t)} y={H - 4} fontSize={10} textAnchor="middle" fill={C.text}>{t}</text>
          </g>
        ))}
        <line x1={x(trueMean)} x2={x(trueMean)} y1={0} y2={H - 16} stroke={C.success} strokeWidth={2} />
        {samples.map(({ m, s }, i) => {
          const half = (z * s) / Math.sqrt(n);
          const hit = Math.abs(m - trueMean) <= half;
          const yy = 8 + i * ((H - 30) / M);
          return (
            <g key={i}>
              <line x1={x(Math.max(35, m - half))} x2={x(Math.min(65, m + half))} y1={yy} y2={yy} stroke={hit ? C.primary : C.danger} strokeWidth={2} />
              <circle cx={x(m)} cy={yy} r={2.2} fill={hit ? C.primary : C.danger} />
            </g>
          );
        })}
      </svg>
    </VizFrame>
  );
}
