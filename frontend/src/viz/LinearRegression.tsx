import { useRef, useState } from "react";
import { Axes, C, Readout, Toggle, VizButton, VizFrame, fmt, linScale, svgPoint } from "./common";

const INITIAL: [number, number][] = [[1, 2.1], [2, 2.9], [3, 4.2], [4, 4.8], [5, 6.3], [6, 6.6], [7, 8.1], [8, 8.4]];

function fit(pts: [number, number][]) {
  const n = pts.length;
  const mx = pts.reduce((s, p) => s + p[0], 0) / n, my = pts.reduce((s, p) => s + p[1], 0) / n;
  let sxy = 0, sxx = 0, sst = 0;
  for (const [x, y] of pts) {
    sxy += (x - mx) * (y - my);
    sxx += (x - mx) ** 2;
    sst += (y - my) ** 2;
  }
  const w = sxx ? sxy / sxx : 0, b = my - w * mx;
  const sse = pts.reduce((s, [x, y]) => s + (y - (w * x + b)) ** 2, 0);
  return { w, b, mse: sse / n, r2: sst ? 1 - sse / sst : 1 };
}

export default function LinearRegression() {
  const [pts, setPts] = useState<[number, number][]>(INITIAL);
  const [showRes, setShowRes] = useState(true);
  const [manual, setManual] = useState(false);
  const [mw, setMw] = useState(0.5);
  const [mb, setMb] = useState(1);
  const ref = useRef<SVGSVGElement>(null);
  const W = 460, H = 320;
  const x = linScale(0, 10, 0, W), y = linScale(0, 10, H, 0);
  const ols = pts.length >= 2 ? fit(pts) : { w: 0, b: 0, mse: 0, r2: 0 };
  const w = manual ? mw : ols.w, b = manual ? mb : ols.b;
  const mse = pts.reduce((s, [px, py]) => s + (py - (w * px + b)) ** 2, 0) / (pts.length || 1);

  return (
    <VizFrame
      title="Linear regression (ordinary least squares)"
      subtitle="Click the plot to add points; click a point to remove it"
      controls={
        <>
          <Toggle label="Show residuals" checked={showRes} onChange={setShowRes} />
          <Toggle label="Fit the line by hand" checked={manual} onChange={setManual} />
          {manual && (
            <>
              <label className="block text-xs text-muted">slope w = {mw.toFixed(2)}<input type="range" min={-2} max={3} step={0.01} value={mw} onChange={(e) => setMw(+e.target.value)} className="w-full accent-[var(--primary)]" /></label>
              <label className="block text-xs text-muted">intercept b = {mb.toFixed(2)}<input type="range" min={-5} max={8} step={0.01} value={mb} onChange={(e) => setMb(+e.target.value)} className="w-full accent-[var(--primary)]" /></label>
            </>
          )}
          <Readout
            items={[
              ["ŷ = w·x + b", `${fmt(w, 3)}x + ${fmt(b, 3)}`],
              ["MSE (this line)", fmt(mse, 4)],
              ["MSE (OLS optimum)", fmt(ols.mse, 4)],
              ["R² (OLS)", fmt(ols.r2, 4)],
              ["n points", pts.length],
            ]}
          />
          <div className="flex gap-2">
            <VizButton onClick={() => setPts(INITIAL)}>Reset</VizButton>
            <VizButton onClick={() => setPts([])}>Clear</VizButton>
            <VizButton onClick={() => setPts([...pts, [9, 1]])}>Add outlier</VizButton>
          </div>
        </>
      }
      footer="OLS chooses w and b to minimise the sum of squared residuals (the vertical dashed segments). One outlier can drag the line a long way — squared error punishes large residuals heavily."
    >
      <svg
        ref={ref}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full cursor-crosshair rounded-lg bg-bg-elev"
        onClick={(e) => {
          if ((e.target as Element).tagName === "circle") return;
          const p = svgPoint(e, ref.current!);
          setPts([...pts, [Math.round(x.invert(p.x) * 10) / 10, Math.round(y.invert(p.y) * 10) / 10]]);
        }}
      >
        <Axes x={x} y={y} width={W} height={H} xTicks={[0, 2, 4, 6, 8, 10]} yTicks={[0, 2, 4, 6, 8, 10]} xLabel="x" yLabel="y" />
        {pts.length >= 2 && <line x1={x(0)} y1={y(b)} x2={x(10)} y2={y(w * 10 + b)} stroke={C.accent} strokeWidth={2.5} />}
        {showRes && pts.map(([px, py], i) => <line key={`r${i}`} x1={x(px)} x2={x(px)} y1={y(py)} y2={y(w * px + b)} stroke={C.danger} strokeDasharray="3 3" />)}
        {pts.map(([px, py], i) => (
          <circle key={i} cx={x(px)} cy={y(py)} r={5} fill={C.primary} className="cursor-pointer" onClick={(e) => { e.stopPropagation(); setPts(pts.filter((_, j) => j !== i)); }} />
        ))}
      </svg>
    </VizFrame>
  );
}
