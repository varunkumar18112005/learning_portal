import { useState } from "react";
import { C, Readout, Segmented, Slider, VizFrame, fmt, linScale } from "./common";

type Dist = "bernoulli" | "binomial" | "poisson" | "uniform" | "normal";

function logFact(n: number) {
  let s = 0;
  for (let i = 2; i <= n; i++) s += Math.log(i);
  return s;
}

export default function Distributions() {
  const [dist, setDist] = useState<Dist>("normal");
  const [p, setP] = useState(0.3);
  const [n, setN] = useState(20);
  const [lambda, setLambda] = useState(4);
  const [a, setA] = useState(-1);
  const [b, setB] = useState(2);
  const [mu, setMu] = useState(0);
  const [sigma, setSigma] = useState(1);
  const W = 480, H = 280, pad = 30;

  let bars: { k: number; v: number }[] = [];
  let curve: [number, number][] = [];
  let mean = 0, variance = 0, xMin = 0, xMax = 1, formula = "";
  if (dist === "bernoulli") {
    bars = [{ k: 0, v: 1 - p }, { k: 1, v: p }];
    mean = p; variance = p * (1 - p); xMin = -0.5; xMax = 1.5;
    formula = "P(X=1)=p, P(X=0)=1−p";
  } else if (dist === "binomial") {
    bars = Array.from({ length: n + 1 }, (_, k) => ({ k, v: Math.exp(logFact(n) - logFact(k) - logFact(n - k) + k * Math.log(p || 1e-12) + (n - k) * Math.log(1 - p || 1e-12)) }));
    mean = n * p; variance = n * p * (1 - p); xMin = -0.5; xMax = n + 0.5;
    formula = "P(X=k) = C(n,k) pᵏ (1−p)ⁿ⁻ᵏ";
  } else if (dist === "poisson") {
    const K = Math.max(15, Math.ceil(lambda * 2.5));
    bars = Array.from({ length: K + 1 }, (_, k) => ({ k, v: Math.exp(-lambda + k * Math.log(lambda) - logFact(k)) }));
    mean = lambda; variance = lambda; xMin = -0.5; xMax = K + 0.5;
    formula = "P(X=k) = λᵏ e⁻λ / k!";
  } else if (dist === "uniform") {
    const lo = Math.min(a, b - 0.1), hi = Math.max(b, a + 0.1);
    xMin = -4; xMax = 4;
    curve = [[xMin, 0], [lo, 0], [lo, 1 / (hi - lo)], [hi, 1 / (hi - lo)], [hi, 0], [xMax, 0]];
    mean = (lo + hi) / 2; variance = (hi - lo) ** 2 / 12;
    formula = "f(x) = 1/(b−a) for a ≤ x ≤ b";
  } else {
    xMin = -5; xMax = 5;
    for (let i = 0; i <= 300; i++) {
      const xv = xMin + (i / 300) * (xMax - xMin);
      curve.push([xv, Math.exp(-((xv - mu) ** 2) / (2 * sigma * sigma)) / (sigma * Math.sqrt(2 * Math.PI))]);
    }
    mean = mu; variance = sigma * sigma;
    formula = "f(x) = exp(−(x−μ)²/2σ²) / (σ√2π)";
  }
  const yMax = Math.max(...bars.map((d) => d.v), ...curve.map((c) => c[1]), 0.05) * 1.15;
  const x = linScale(xMin, xMax, pad, W - 10), y = linScale(0, yMax, H - pad, 10);
  const bw = bars.length ? Math.max(2, (x(1) - x(0)) * 0.8) : 0;

  return (
    <VizFrame
      title="Probability distributions"
      subtitle={formula}
      controls={
        <>
          <Segmented label="Distribution" value={dist} onChange={setDist} options={(["bernoulli", "binomial", "poisson", "uniform", "normal"] as Dist[]).map((d) => ({ value: d, label: d }))} />
          {(dist === "bernoulli" || dist === "binomial") && <Slider label="p (success probability)" value={p} min={0.01} max={0.99} step={0.01} onChange={setP} />}
          {dist === "binomial" && <Slider label="n (trials)" value={n} min={1} max={60} step={1} onChange={setN} />}
          {dist === "poisson" && <Slider label="λ (rate)" value={lambda} min={0.2} max={20} step={0.1} onChange={setLambda} />}
          {dist === "uniform" && (<><Slider label="a" value={a} min={-4} max={3.5} step={0.1} onChange={setA} /><Slider label="b" value={b} min={-3.5} max={4} step={0.1} onChange={setB} /></>)}
          {dist === "normal" && (<><Slider label="μ (mean)" value={mu} min={-3} max={3} step={0.1} onChange={setMu} /><Slider label="σ (std dev)" value={sigma} min={0.2} max={3} step={0.05} onChange={setSigma} /></>)}
          <Readout items={[["E[X]", fmt(mean)], ["Var(X)", fmt(variance)], ["Std", fmt(Math.sqrt(variance))]]} />
          {dist === "normal" && <p className="text-xs text-muted">Shaded: μ ± σ contains ≈ 68.3% of the mass; ± 2σ ≈ 95.4%.</p>}
          {dist === "binomial" && n * p > 5 && n * (1 - p) > 5 && <p className="text-xs text-muted">np and n(1−p) &gt; 5: the binomial is well approximated by a normal (dashed).</p>}
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg bg-bg-elev">
        <line x1={pad} x2={W - 10} y1={H - pad} y2={H - pad} stroke={C.axis} />
        {dist === "normal" && <rect x={x(mu - sigma)} width={x(mu + sigma) - x(mu - sigma)} y={10} height={H - pad - 10} fill={C.accent} fillOpacity={0.08} />}
        {bars.map((d) => (
          <rect key={d.k} x={x(d.k) - bw / 2} width={bw} y={y(d.v)} height={H - pad - y(d.v)} fill={C.primary} rx={2}>
            <title>{`P(X=${d.k}) = ${d.v.toFixed(4)}`}</title>
          </rect>
        ))}
        {bars.length > 0 && bars.length <= 25 && bars.map((d) => <text key={`t${d.k}`} x={x(d.k)} y={H - pad + 14} fontSize={9} fill={C.text} textAnchor="middle">{d.k}</text>)}
        {dist === "binomial" && n * p > 5 && n * (1 - p) > 5 && (
          <path fill="none" stroke={C.warning} strokeDasharray="4 3" strokeWidth={1.5} d={Array.from({ length: 200 }, (_, i) => { const xv = xMin + (i / 199) * (xMax - xMin); const s = Math.sqrt(variance); return `${i ? "L" : "M"}${x(xv)},${y(Math.exp(-((xv - mean) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI)))}`; }).join("")} />
        )}
        {curve.length > 0 && <path d={curve.map((c, i) => `${i ? "L" : "M"}${x(c[0])},${y(c[1])}`).join("")} fill={C.primary} fillOpacity={0.15} stroke={C.primary} strokeWidth={2.5} />}
        {curve.length > 0 && [-4, -2, 0, 2, 4].map((t) => <text key={t} x={x(t)} y={H - pad + 14} fontSize={9} fill={C.text} textAnchor="middle">{t}</text>)}
        <line x1={x(mean)} x2={x(mean)} y1={10} y2={H - pad} stroke={C.danger} strokeDasharray="4 3" />
        <text x={x(mean) + 4} y={20} fontSize={10} fill={C.danger}>mean</text>
      </svg>
    </VizFrame>
  );
}
