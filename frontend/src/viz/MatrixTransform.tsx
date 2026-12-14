import { useState } from "react";
import { C, Readout, Segmented, Slider, VizFrame, fmt, linScale } from "./common";

const PRESETS: Record<string, [number, number, number, number]> = {
  identity: [1, 0, 0, 1],
  scale: [2, 0, 0, 0.5],
  rotation: [0.707, -0.707, 0.707, 0.707],
  shear: [1, 1, 0, 1],
  symmetric: [2, 1, 1, 2],
  singular: [1, 2, 0.5, 1],
  reflection: [1, 0, 0, -1],
};

function eig2(a: number, b: number, c: number, d: number) {
  const tr = a + d, det = a * d - b * c;
  const disc = (tr * tr) / 4 - det;
  if (disc < -1e-12) return { real: false as const, re: tr / 2, im: Math.sqrt(-disc) };
  const s = Math.sqrt(Math.max(0, disc));
  const vals = [tr / 2 + s, tr / 2 - s];
  const vecs = vals.map((l) => {
    let v: [number, number];
    if (Math.abs(b) > 1e-9) v = [b, l - a];
    else if (Math.abs(c) > 1e-9) v = [l - d, c];
    else v = l === a ? [1, 0] : [0, 1];
    const n = Math.hypot(v[0], v[1]) || 1;
    return [v[0] / n, v[1] / n] as [number, number];
  });
  return { real: true as const, vals, vecs };
}

export default function MatrixTransform() {
  const [m, setM] = useState<[number, number, number, number]>([2, 1, 1, 2]);
  const [preset, setPreset] = useState("symmetric");
  const [a, b, c, d] = m;
  const W = 420, R = 4;
  const x = linScale(-R, R, 0, W), y = linScale(-R, R, W, 0);
  const T = (px: number, py: number): [number, number] => [a * px + b * py, c * px + d * py];
  const det = a * d - b * c;
  const e = eig2(a, b, c, d);
  const lines: JSX.Element[] = [];
  for (let k = -6; k <= 6; k++) {
    const p1 = T(k, -6), p2 = T(k, 6), q1 = T(-6, k), q2 = T(6, k);
    lines.push(<line key={`v${k}`} x1={x(p1[0])} y1={y(p1[1])} x2={x(p2[0])} y2={y(p2[1])} stroke={C.primary} strokeOpacity={k === 0 ? 0.9 : 0.35} strokeWidth={k === 0 ? 1.5 : 1} />);
    lines.push(<line key={`h${k}`} x1={x(q1[0])} y1={y(q1[1])} x2={x(q2[0])} y2={y(q2[1])} stroke={C.primary} strokeOpacity={k === 0 ? 0.9 : 0.35} strokeWidth={k === 0 ? 1.5 : 1} />);
  }
  const sq = [T(0, 0), T(1, 0), T(1, 1), T(0, 1)];
  const set = (i: number, v: number) => {
    const n = [...m] as typeof m;
    n[i] = v;
    setM(n);
    setPreset("");
  };
  const arrow = (to: [number, number], color: string, key: string, label?: string) => (
    <g key={key}>
      <line x1={x(0)} y1={y(0)} x2={x(to[0])} y2={y(to[1])} stroke={color} strokeWidth={2.5} markerEnd={`url(#mt-${key})`} />
      <defs>
        <marker id={`mt-${key}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill={color} />
        </marker>
      </defs>
      {label && <text x={x(to[0]) + 6} y={y(to[1]) - 6} fontSize={11} fill={color}>{label}</text>}
    </g>
  );

  return (
    <VizFrame
      title="Matrix as a transformation of space"
      subtitle="Columns of A are where the basis vectors î and ĵ land"
      controls={
        <>
          <Segmented label="Preset" value={preset} onChange={(p) => { setPreset(p); setM(PRESETS[p]); }} options={Object.keys(PRESETS).map((k) => ({ value: k, label: k }))} />
          <div className="grid grid-cols-2 gap-x-3">
            <Slider label="a₁₁" value={a} min={-3} max={3} step={0.05} onChange={(v) => set(0, v)} />
            <Slider label="a₁₂" value={b} min={-3} max={3} step={0.05} onChange={(v) => set(1, v)} />
            <Slider label="a₂₁" value={c} min={-3} max={3} step={0.05} onChange={(v) => set(2, v)} />
            <Slider label="a₂₂" value={d} min={-3} max={3} step={0.05} onChange={(v) => set(3, v)} />
          </div>
          <div className="rounded-lg bg-surface-2 p-3 text-center font-mono text-sm">
            A = [[{fmt(a, 2)}, {fmt(b, 2)}], [{fmt(c, 2)}, {fmt(d, 2)}]]
          </div>
          <Readout
            items={[
              ["det(A)", fmt(det, 3)],
              ["Area scale", `${fmt(Math.abs(det), 2)}×`],
              ["Orientation", det < 0 ? "flipped" : det === 0 ? "collapsed" : "kept"],
              ["λ₁", e.real ? fmt(e.vals[0], 3) : `${fmt(e.re, 2)}+${fmt(e.im, 2)}i`],
              ["λ₂", e.real ? fmt(e.vals[1], 3) : `${fmt(e.re, 2)}−${fmt(e.im, 2)}i`],
              ["Rank", Math.abs(det) > 1e-6 ? "2" : Math.abs(a) + Math.abs(b) + Math.abs(c) + Math.abs(d) > 1e-9 ? "1" : "0"],
            ]}
          />
        </>
      }
      footer={e.real ? "Dashed lines are the eigenvector directions: vectors on them only stretch (by λ), never rotate." : "Complex eigenvalues: this matrix rotates every direction, so no real eigenvector exists."}
    >
      <svg viewBox={`0 0 ${W} ${W}`} className="mx-auto w-full max-w-[460px] rounded-lg bg-bg-elev">
        {[-4, -3, -2, -1, 0, 1, 2, 3, 4].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={0} y2={W} stroke={C.grid} strokeWidth={0.6} />
            <line y1={y(t)} y2={y(t)} x1={0} x2={W} stroke={C.grid} strokeWidth={0.6} />
          </g>
        ))}
        {lines}
        <polygon points={sq.map((p) => `${x(p[0])},${y(p[1])}`).join(" ")} fill={C.accent} fillOpacity={0.25} stroke={C.accent} />
        {e.real && e.vecs.map((v, i) => (
          <line key={i} x1={x(-v[0] * 6)} y1={y(-v[1] * 6)} x2={x(v[0] * 6)} y2={y(v[1] * 6)} stroke={C.warning} strokeDasharray="5 4" strokeWidth={1.5} />
        ))}
        {arrow([a, c], "var(--success)", "i", "Aî")}
        {arrow([b, d], "var(--danger)", "j", "Aĵ")}
      </svg>
    </VizFrame>
  );
}
