import { useMemo, useState } from "react";
import { C, Readout, Slider, VizButton, VizFrame, fmt, gaussian, linScale, mulberry32 } from "./common";
import { polyfit, polyval } from "./linalg";

const truth = (x: number) => Math.sin(Math.PI * x);

export default function BiasVariance() {
  const [degree, setDegree] = useState(3);
  const [nTrain, setNTrain] = useState(15);
  const [noise, setNoise] = useState(0.25);
  const [lambda, setLambda] = useState(0);
  const [seed, setSeed] = useState(4);

  const { train, test } = useMemo(() => {
    const r = mulberry32(seed);
    const mk = (n: number) => Array.from({ length: n }, () => { const x = r() * 2 - 1; return [x, truth(x) + noise * gaussian(r)] as [number, number]; });
    return { train: mk(nTrain), test: mk(200) };
  }, [nTrain, noise, seed]);

  const ridge = lambda === 0 ? 1e-8 : 10 ** lambda;
  const mse = (c: number[], data: [number, number][]) => data.reduce((s, [x, y]) => s + (y - polyval(c, x)) ** 2, 0) / data.length;
  const curve = useMemo(() => Array.from({ length: 13 }, (_, d) => {
    const c = polyfit(train.map((p) => p[0]), train.map((p) => p[1]), d, ridge);
    return { d, train: mse(c, train), test: mse(c, test) };
  }), [train, test, ridge]);
  const coef = polyfit(train.map((p) => p[0]), train.map((p) => p[1]), degree, ridge);
  const W = 460, H = 280;
  const x = linScale(-1.05, 1.05, 0, W), y = linScale(-2, 2, H, 0);
  const cx = linScale(0, 12, 30, 300), cy = linScale(0, Math.min(1.5, Math.max(...curve.map((c) => c.test)) * 1.1), 150, 10);
  const verdict = degree <= 1 ? "Underfitting (high bias): the model is too simple to capture the curve." : curve[degree].test > curve[degree].train * 2.5 && degree >= 7 ? "Overfitting (high variance): it chases noise in the training points." : "Balanced: low error on both training and unseen data.";

  return (
    <VizFrame
      title="Bias–variance trade-off with polynomial regression"
      subtitle="True function sin(πx) + Gaussian noise"
      controls={
        <>
          <Slider label="Polynomial degree" value={degree} min={0} max={12} step={1} onChange={setDegree} />
          <Slider label="Training points" value={nTrain} min={6} max={80} step={1} onChange={setNTrain} />
          <Slider label="Noise σ" value={noise} min={0} max={0.8} step={0.01} onChange={setNoise} />
          <Slider label="L2 penalty log₁₀ λ (0 = off)" value={lambda} min={-6} max={0} step={0.5} onChange={(v) => setLambda(v === 0 ? 0 : v)} format={(v) => (v === 0 ? "off" : `1e${v}`)} />
          <VizButton onClick={() => setSeed((s) => s + 1)}>New training sample</VizButton>
          <Readout items={[["Train MSE", fmt(curve[degree].train, 4)], ["Test MSE", fmt(curve[degree].test, 4)], ["Irreducible σ²", fmt(noise * noise, 4)]]} />
          <p className="text-xs text-muted">{verdict}</p>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg bg-bg-elev">
        <line x1={0} x2={W} y1={y(0)} y2={y(0)} stroke={C.grid} />
        <path d={Array.from({ length: 200 }, (_, i) => { const xv = -1 + (2 * i) / 199; return `${i ? "L" : "M"}${x(xv)},${y(truth(xv))}`; }).join("")} fill="none" stroke={C.success} strokeDasharray="5 4" strokeWidth={1.5} />
        <path d={Array.from({ length: 300 }, (_, i) => { const xv = -1 + (2 * i) / 299; return `${i ? "L" : "M"}${x(xv)},${y(Math.max(-3, Math.min(3, polyval(coef, xv))))}`; }).join("")} fill="none" stroke={C.accent} strokeWidth={2.5} />
        {train.map(([px, py], i) => <circle key={i} cx={x(px)} cy={y(py)} r={4} fill={C.primary} />)}
      </svg>
      <svg viewBox="0 0 320 170" className="mt-3 w-full max-w-[420px] rounded-lg bg-bg-elev">
        <text x={30} y={166} fontSize={9} fill={C.text}>degree →</text>
        <path d={curve.map((c, i) => `${i ? "L" : "M"}${cx(c.d)},${cy(Math.min(c.train, 1.5))}`).join("")} fill="none" stroke={C.primary} strokeWidth={2} />
        <path d={curve.map((c, i) => `${i ? "L" : "M"}${cx(c.d)},${cy(Math.min(c.test, 1.5))}`).join("")} fill="none" stroke={C.danger} strokeWidth={2} />
        <line x1={cx(degree)} x2={cx(degree)} y1={5} y2={150} stroke={C.warning} strokeDasharray="3 3" />
        <text x={250} y={20} fontSize={10} fill={C.primary}>train</text>
        <text x={250} y={34} fontSize={10} fill={C.danger}>test</text>
      </svg>
    </VizFrame>
  );
}
