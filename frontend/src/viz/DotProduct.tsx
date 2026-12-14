import { useRef, useState } from "react";
import { C, Readout, VizFrame, fmt, linScale, svgPoint } from "./common";

export default function DotProduct() {
  const [a, setA] = useState<[number, number]>([3, 1]);
  const [b, setB] = useState<[number, number]>([1.5, 2.5]);
  const [drag, setDrag] = useState<"a" | "b" | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const W = 420, R = 4;
  const x = linScale(-R, R, 0, W), y = linScale(-R, R, W, 0);
  const dot = a[0] * b[0] + a[1] * b[1];
  const na = Math.hypot(...a), nb = Math.hypot(...b);
  const cos = dot / (na * nb || 1);
  const angle = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
  const projLen = dot / (na || 1);
  const proj: [number, number] = [(a[0] / (na || 1)) * projLen, (a[1] / (na || 1)) * projLen];

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!drag || !svgRef.current) return;
    const p = svgPoint(e, svgRef.current);
    const v: [number, number] = [Math.round(x.invert(p.x) * 10) / 10, Math.round(y.invert(p.y) * 10) / 10];
    if (drag === "a") setA(v);
    else setB(v);
  };

  return (
    <VizFrame
      title="Dot product, projection and cosine similarity"
      subtitle="Drag the tips of a (blue) and b (violet)"
      controls={
        <>
          <Readout
            items={[
              ["a", `(${a[0]}, ${a[1]})`],
              ["b", `(${b[0]}, ${b[1]})`],
              ["a·b = a₁b₁ + a₂b₂", fmt(dot, 2)],
              ["‖a‖, ‖b‖", `${fmt(na, 2)}, ${fmt(nb, 2)}`],
              ["cos θ", fmt(cos, 3)],
              ["θ", `${fmt(angle, 1)}°`],
              ["proj of b on a (length)", fmt(projLen, 2)],
            ]}
          />
          <p className="text-xs text-muted">
            {Math.abs(cos) < 0.05 ? "Orthogonal: a·b ≈ 0 — the vectors share no direction." : cos > 0 ? "Positive: the vectors point in a similar direction." : "Negative: the vectors point in opposing directions."} Cosine similarity is how embedding search scores documents.
          </p>
        </>
      }
    >
      <svg ref={svgRef} viewBox={`0 0 ${W} ${W}`} className="mx-auto w-full max-w-[460px] touch-none select-none rounded-lg bg-bg-elev" onMouseMove={onMove} onMouseUp={() => setDrag(null)} onMouseLeave={() => setDrag(null)}>
        {[-4, -3, -2, -1, 0, 1, 2, 3, 4].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={0} y2={W} stroke={C.grid} strokeWidth={t === 0 ? 1.4 : 0.6} />
            <line y1={y(t)} y2={y(t)} x1={0} x2={W} stroke={C.grid} strokeWidth={t === 0 ? 1.4 : 0.6} />
          </g>
        ))}
        <line x1={x(b[0])} y1={y(b[1])} x2={x(proj[0])} y2={y(proj[1])} stroke={C.text} strokeDasharray="4 4" />
        <line x1={x(0)} y1={y(0)} x2={x(proj[0])} y2={y(proj[1])} stroke={C.success} strokeWidth={6} strokeOpacity={0.5} />
        <line x1={x(0)} y1={y(0)} x2={x(a[0])} y2={y(a[1])} stroke={C.primary} strokeWidth={3} />
        <line x1={x(0)} y1={y(0)} x2={x(b[0])} y2={y(b[1])} stroke={C.accent} strokeWidth={3} />
        <circle cx={x(a[0])} cy={y(a[1])} r={9} fill={C.primary} className="cursor-grab" onMouseDown={() => setDrag("a")} />
        <circle cx={x(b[0])} cy={y(b[1])} r={9} fill={C.accent} className="cursor-grab" onMouseDown={() => setDrag("b")} />
        <text x={x(a[0]) + 12} y={y(a[1])} fontSize={13} fill={C.primary}>a</text>
        <text x={x(b[0]) + 12} y={y(b[1])} fontSize={13} fill={C.accent}>b</text>
      </svg>
    </VizFrame>
  );
}
