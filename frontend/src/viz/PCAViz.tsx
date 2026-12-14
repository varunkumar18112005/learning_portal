import { useMemo, useState } from "react";
import { C, Readout, Slider, Toggle, VizFrame, fmt, gaussian, linScale, mulberry32 } from "./common";

export default function PCAViz() {
  const [corr, setCorr] = useState(0.8);
  const [spread, setSpread] = useState(2);
  const [showProj, setShowProj] = useState(true);
  const [seed, setSeed] = useState(3);
  const pts = useMemo(() => {
    const r = mulberry32(seed);
    return Array.from({ length: 80 }, () => {
      const u = gaussian(r) * spread, v = gaussian(r) * 0.7;
      // correlated pair: rotate by angle based on corr
      const th = Math.atan(corr * 1.5);
      return [u * Math.cos(th) - v * Math.sin(th), u * Math.sin(th) + v * Math.cos(th)] as [number, number];
    });
  }, [corr, spread, seed]);

  const n = pts.length;
  const mx = pts.reduce((s, p) => s + p[0], 0) / n, my = pts.reduce((s, p) => s + p[1], 0) / n;
  let sxx = 0, syy = 0, sxy = 0;
  for (const [px, py] of pts) {
    sxx += (px - mx) ** 2;
    syy += (py - my) ** 2;
    sxy += (px - mx) * (py - my);
  }
  sxx /= n - 1; syy /= n - 1; sxy /= n - 1;
  const tr = sxx + syy, det = sxx * syy - sxy * sxy;
  const disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
  const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
  let v1: [number, number] = Math.abs(sxy) > 1e-9 ? [sxy, l1 - sxx] : sxx >= syy ? [1, 0] : [0, 1];
  const nv = Math.hypot(...v1);
  v1 = [v1[0] / nv, v1[1] / nv];
  const v2: [number, number] = [-v1[1], v1[0]];
  const W = 420, R = 6;
  const x = linScale(-R, R, 0, W), y = linScale(-R, R, W, 0);

  return (
    <VizFrame
      title="Principal Component Analysis"
      subtitle="PC1 = eigenvector of the covariance matrix with the largest eigenvalue"
      controls={
        <>
          <Slider label="Correlation strength" value={corr} min={-1.5} max={1.5} step={0.05} onChange={setCorr} />
          <Slider label="Spread along main axis" value={spread} min={0.5} max={3} step={0.1} onChange={setSpread} />
          <Toggle label="Show projections onto PC1" checked={showProj} onChange={setShowProj} />
          <button className="text-xs text-primary hover:underline cursor-pointer" onClick={() => setSeed((s) => s + 1)}>Resample data</button>
          <Readout
            items={[
              ["Cov", `[[${fmt(sxx, 2)}, ${fmt(sxy, 2)}], [${fmt(sxy, 2)}, ${fmt(syy, 2)}]]`],
              ["λ₁ (PC1 variance)", fmt(l1, 3)],
              ["λ₂ (PC2 variance)", fmt(l2, 3)],
              ["Explained by PC1", `${fmt((100 * l1) / (l1 + l2), 1)}%`],
              ["PC1 direction", `(${fmt(v1[0], 2)}, ${fmt(v1[1], 2)})`],
            ]}
          />
        </>
      }
      footer="Projecting onto PC1 keeps the most variance possible in one dimension; the dashed segments are the reconstruction error PCA minimises."
    >
      <svg viewBox={`0 0 ${W} ${W}`} className="mx-auto w-full max-w-[460px] rounded-lg bg-bg-elev">
        {[-6, -4, -2, 0, 2, 4, 6].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={0} y2={W} stroke={C.grid} strokeWidth={t === 0 ? 1.2 : 0.5} />
            <line y1={y(t)} y2={y(t)} x1={0} x2={W} stroke={C.grid} strokeWidth={t === 0 ? 1.2 : 0.5} />
          </g>
        ))}
        {showProj && pts.map(([px, py], i) => {
          const t = (px - mx) * v1[0] + (py - my) * v1[1];
          const qx = mx + t * v1[0], qy = my + t * v1[1];
          return (
            <g key={`p${i}`}>
              <line x1={x(px)} y1={y(py)} x2={x(qx)} y2={y(qy)} stroke={C.text} strokeOpacity={0.4} strokeDasharray="2 2" />
              <circle cx={x(qx)} cy={y(qy)} r={2} fill={C.warning} />
            </g>
          );
        })}
        {pts.map(([px, py], i) => <circle key={i} cx={x(px)} cy={y(py)} r={3.2} fill={C.primary} fillOpacity={0.75} />)}
        <line x1={x(mx - v1[0] * 2 * Math.sqrt(l1))} y1={y(my - v1[1] * 2 * Math.sqrt(l1))} x2={x(mx + v1[0] * 2 * Math.sqrt(l1))} y2={y(my + v1[1] * 2 * Math.sqrt(l1))} stroke={C.danger} strokeWidth={3} />
        <line x1={x(mx - v2[0] * 2 * Math.sqrt(Math.max(l2, 0)))} y1={y(my - v2[1] * 2 * Math.sqrt(Math.max(l2, 0)))} x2={x(mx + v2[0] * 2 * Math.sqrt(Math.max(l2, 0)))} y2={y(my + v2[1] * 2 * Math.sqrt(Math.max(l2, 0)))} stroke={C.success} strokeWidth={3} />
        <text x={x(mx + v1[0] * 2 * Math.sqrt(l1)) + 6} y={y(my + v1[1] * 2 * Math.sqrt(l1))} fill={C.danger} fontSize={12}>PC1</text>
        <text x={x(mx + v2[0] * 2 * Math.sqrt(Math.max(l2, 0))) + 6} y={y(my + v2[1] * 2 * Math.sqrt(Math.max(l2, 0)))} fill={C.success} fontSize={12}>PC2</text>
      </svg>
    </VizFrame>
  );
}
