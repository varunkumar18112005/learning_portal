import { Pause, Play } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Readout, Segmented, Slider, Toggle, VizButton, VizFrame, fmt } from "./common";

const N = 10;
const IMAGES: Record<string, number[][]> = {
  square: Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (i >= 2 && i <= 7 && j >= 2 && j <= 7 ? 1 : 0))),
  diagonal: Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (Math.abs(i - j) <= 1 ? 1 : 0))),
  cross: Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (i === 4 || i === 5 || j === 4 || j === 5 ? 1 : 0))),
  gradient: Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => j / (N - 1) + 0 * i)),
};
const KERNELS: Record<string, { k: number[][]; label: string }> = {
  vertical: { k: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], label: "Sobel vertical edges" },
  horizontal: { k: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], label: "Sobel horizontal edges" },
  blur: { k: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]], label: "Box blur" },
  sharpen: { k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], label: "Sharpen" },
  laplacian: { k: [[0, 1, 0], [1, -4, 1], [0, 1, 0]], label: "Laplacian (all edges)" },
};

export default function ConvolutionViz() {
  const [img, setImg] = useState("square");
  const [kern, setKern] = useState("vertical");
  const [stride, setStride] = useState(1);
  const [pad, setPad] = useState(false);
  const [relu, setRelu] = useState(false);
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);
  const I = IMAGES[img], K = KERNELS[kern].k;
  const P = pad ? 1 : 0;
  const padded = useMemo(() => Array.from({ length: N + 2 * P }, (_, i) => Array.from({ length: N + 2 * P }, (_, j) => I[i - P]?.[j - P] ?? 0)), [I, P]);
  const outN = Math.floor((N + 2 * P - 3) / stride) + 1;
  const out = useMemo(() => Array.from({ length: outN }, (_, oi) => Array.from({ length: outN }, (_, oj) => {
    let s = 0;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += padded[oi * stride + a][oj * stride + b] * K[a][b];
    return relu ? Math.max(0, s) : s;
  })), [padded, K, stride, outN, relu]);
  const total = outN * outN;
  useEffect(() => { setPos(0); }, [img, kern, stride, pad]);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setPos((p) => (p + 1) % total), 260);
    return () => clearInterval(id);
  }, [playing, total]);
  const oi = Math.floor(pos / outN), oj = pos % outN;
  const terms: string[] = [];
  let sum = 0;
  for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) { const v = padded[oi * stride + a][oj * stride + b]; sum += v * K[a][b]; if (v !== 0) terms.push(`${fmt(v, 1)}×${fmt(K[a][b], 2)}`); }
  const maxAbs = Math.max(1e-9, ...out.flat().map(Math.abs));
  const C1 = 24;
  const gridIn = N + 2 * P;

  return (
    <VizFrame
      title="Convolution: sliding a filter over an image"
      subtitle={`${KERNELS[kern].label} · output size = ⌊(${N} + 2·${P} − 3)/${stride}⌋ + 1 = ${outN}`}
      controls={
        <>
          <Segmented label="Image" value={img} onChange={setImg} options={Object.keys(IMAGES).map((k) => ({ value: k, label: k }))} />
          <Segmented label="Kernel" value={kern} onChange={setKern} options={Object.keys(KERNELS).map((k) => ({ value: k, label: k }))} />
          <Slider label="Stride" value={stride} min={1} max={3} step={1} onChange={setStride} />
          <Toggle label="Zero padding (same size)" checked={pad} onChange={setPad} />
          <Toggle label="Apply ReLU to feature map" checked={relu} onChange={setRelu} />
          <div className="flex gap-2">
            <VizButton primary onClick={() => setPlaying((p) => !p)}>{playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}{playing ? "Pause" : "Slide"}</VizButton>
            <VizButton onClick={() => setPos((p) => (p + 1) % total)}>Step</VizButton>
          </div>
          <Readout items={[["Output cell", `(${oi}, ${oj})`], ["Σ input × kernel", fmt(sum, 3)], ["Parameters in kernel", "9 (+1 bias)"]]} />
        </>
      }
      footer={<span className="font-mono">out[{oi},{oj}] = {terms.length ? terms.join(" + ") : "0"} = {fmt(sum, 3)}{relu ? ` → ReLU = ${fmt(Math.max(0, sum), 3)}` : ""}</span>}
    >
      <div className="flex flex-wrap items-start justify-center gap-6">
        <div>
          <div className="mb-1 text-xs text-muted">Input {pad ? "(padded)" : ""}</div>
          <svg viewBox={`0 0 ${gridIn * C1} ${gridIn * C1}`} width={Math.min(260, gridIn * C1)} className="rounded">
            {padded.map((row, i) => row.map((v, j) => <rect key={`${i}-${j}`} x={j * C1} y={i * C1} width={C1 - 1} height={C1 - 1} fill={`rgba(231,234,243,${0.06 + v * 0.9})`} />))}
            <rect x={oj * stride * C1} y={oi * stride * C1} width={3 * C1 - 1} height={3 * C1 - 1} fill="none" stroke="#ff5d73" strokeWidth={3} />
          </svg>
        </div>
        <div>
          <div className="mb-1 text-xs text-muted">Kernel</div>
          <div className="grid grid-cols-3 gap-0.5 font-mono text-[11px]">
            {K.flat().map((v, i) => <div key={i} className="flex h-9 w-11 items-center justify-center rounded" style={{ background: v > 0 ? "var(--primary-soft)" : v < 0 ? "var(--danger-soft)" : "var(--surface-2)" }}>{Number.isInteger(v) ? v : v.toFixed(2)}</div>)}
          </div>
        </div>
        <div>
          <div className="mb-1 text-xs text-muted">Feature map</div>
          <svg viewBox={`0 0 ${outN * C1} ${outN * C1}`} width={Math.min(260, outN * C1)} className="rounded">
            {out.map((row, i) => row.map((v, j) => {
              const idx = i * outN + j;
              const t = v / maxAbs;
              return <rect key={`${i}-${j}`} x={j * C1} y={i * C1} width={C1 - 1} height={C1 - 1} fill={idx > pos ? "var(--surface-2)" : t >= 0 ? `rgba(109,141,255,${0.1 + t * 0.9})` : `rgba(248,113,113,${0.1 - t * 0.9})`} stroke={idx === pos ? "#ff5d73" : "none"} strokeWidth={2} />;
            }))}
          </svg>
        </div>
      </div>
    </VizFrame>
  );
}
