import { useMemo, useState } from "react";
import { Readout, Segmented, Slider, Toggle, VizFrame, fmt } from "./common";

/*
 * A hand-built, interpretable attention head. Each token gets a 6-d feature embedding
 * [noun, animate, verb, pronoun, adjective, function-word]. The query projection W_Q is
 * designed so that pronouns look for animate nouns, adjectives and verbs look for nouns,
 * and nouns look at their modifiers. Scores are real scaled dot products q·k/√d.
 */
const LEX: Record<string, number[]> = {
  animal: [1, 1, 0, 0, 0, 0], cat: [1, 1, 0, 0, 0, 0], dog: [1, 1, 0, 0, 0, 0], robot: [1, 0.3, 0, 0, 0, 0], engineer: [1, 1, 0, 0, 0, 0], model: [1, 0, 0, 0, 0, 0],
  street: [1, 0, 0, 0, 0, 0], road: [1, 0, 0, 0, 0, 0], data: [1, 0, 0, 0, 0, 0], bug: [1, 0, 0, 0, 0, 0], code: [1, 0, 0, 0, 0, 0], mat: [1, 0, 0, 0, 0, 0],
  it: [0, 0, 0, 1, 0, 0], she: [0, 0, 0, 1, 0, 0], he: [0, 0, 0, 1, 0, 0], they: [0, 0, 0, 1, 0, 0],
  cross: [0, 0, 1, 0, 0, 0], was: [0, 0, 1, 0, 0, 0.3], sat: [0, 0, 1, 0, 0, 0], fixed: [0, 0, 1, 0, 0, 0], trained: [0, 0, 1, 0, 0, 0], "didn't": [0, 0, 1, 0, 0, 0.3], found: [0, 0, 1, 0, 0, 0],
  tired: [0, 0, 0, 0, 1, 0], wide: [0, 0, 0, 0, 1, 0], large: [0, 0, 0, 0, 1, 0], noisy: [0, 0, 0, 0, 1, 0], tiny: [0, 0, 0, 0, 1, 0], lazy: [0, 0, 0, 0, 1, 0],
};
const FUNC = [0, 0, 0, 0, 0, 1];
// Rows = query features, cols = what that query looks for in keys.
const WQ = [
  [0, 0, 0, 0, 1.2, 0], // noun → adjectives
  [0, 0, 0, 0, 0, 0],
  [1.4, 0.6, 0, 0, 0, 0], // verb → nouns (animate subjects a bit more)
  [0.8, 2.6, 0, 0, 0, 0], // pronoun → animate nouns
  [1.6, 0.4, 0, 0, 0, 0], // adjective → nouns
  [0.2, 0, 0.2, 0, 0, 0.4], // function word → weak, diffuse
];

const SENTENCES = [
  "The animal didn't cross the street because it was too tired",
  "The engineer fixed the bug because she found the noisy data",
  "The cat sat on the mat",
];

export default function AttentionViz() {
  const [sentence, setSentence] = useState(SENTENCES[0]);
  const [temp, setTemp] = useState(1);
  const [causal, setCausal] = useState(false);
  const [posBias, setPosBias] = useState(true);
  const [row, setRow] = useState(7);
  const tokens = useMemo(() => sentence.trim().split(/\s+/).slice(0, 14), [sentence]);
  const X = tokens.map((t) => LEX[t.toLowerCase().replace(/[^a-z']/g, "")] ?? FUNC);
  const d = 6;
  const Q = X.map((x) => WQ[0].map((_, c) => x.reduce((s, xi, r) => s + xi * WQ[r][c], 0)));
  const K = X;
  const scores = Q.map((q, i) => K.map((k, j) => {
    let s = q.reduce((acc, qi, c) => acc + qi * k[c], 0) / Math.sqrt(d) * 3;
    if (posBias) s -= 0.12 * Math.abs(i - j);
    if (i === j) s -= 0.5;
    return causal && j > i ? -Infinity : s;
  }));
  const weights = scores.map((r) => {
    const m = Math.max(...r.filter(Number.isFinite));
    const e = r.map((s) => (Number.isFinite(s) ? Math.exp((s - m) / temp) : 0));
    const z = e.reduce((a, b) => a + b, 0) || 1;
    return e.map((v) => v / z);
  });
  const r = Math.min(row, tokens.length - 1);
  const top = weights[r].map((w, j) => ({ w, j })).sort((a, b) => b.w - a.w).slice(0, 3);
  const cell = Math.min(36, 460 / tokens.length);
  const lab = 92;

  return (
    <VizFrame
      title="Self-attention: who does each token look at?"
      subtitle="Attention(Q,K,V) = softmax(QKᵀ/√d) V — click a row to inspect one query"
      controls={
        <>
          <Segmented label="Sentence" value={sentence} onChange={(s) => { setSentence(s); const ws = s.toLowerCase().split(" "); const k = ws.findIndex((w) => ["it", "she", "he", "they"].includes(w)); setRow(k >= 0 ? k : 1); }} options={SENTENCES.map((s, i) => ({ value: s, label: `#${i + 1}` }))} />
          <input value={sentence} onChange={(e) => setSentence(e.target.value)} className="h-8 w-full rounded-md border border-border bg-bg-elev px-2 text-xs text-fg" aria-label="Custom sentence" />
          <Slider label="Softmax temperature" value={temp} min={0.1} max={3} step={0.05} onChange={setTemp} />
          <Toggle label="Causal mask (GPT-style decoder)" checked={causal} onChange={setCausal} />
          <Toggle label="Locality bias" checked={posBias} onChange={setPosBias} />
          <Readout items={[["Query token", `"${tokens[r]}"`], ...top.map((t, i) => [`#${i + 1} attends to`, `"${tokens[t.j]}" ${fmt(t.w * 100, 1)}%`] as [string, string])]} />
          <p className="text-xs text-muted">Low temperature → near one-hot attention; high → uniform. With the causal mask a token can only attend to earlier positions, which is how GPT generates left-to-right.</p>
        </>
      }
      footer="This head uses hand-designed embeddings so its behaviour is interpretable (pronouns → animate nouns, adjectives → nouns). Real models learn W_Q, W_K, W_V from data, and use many heads in parallel."
    >
      <div className="overflow-x-auto">
        <svg viewBox={`0 0 ${lab + cell * tokens.length + 4} ${lab + cell * tokens.length + 4}`} className="w-full min-w-[380px] max-w-[560px]">
          {tokens.map((t, j) => <text key={`c${j}`} transform={`translate(${lab + j * cell + cell / 2},${lab - 6}) rotate(-50)`} fontSize={10} fill="var(--fg-muted)">{t}</text>)}
          {tokens.map((t, i) => (
            <g key={`r${i}`} onClick={() => setRow(i)} className="cursor-pointer">
              <text x={lab - 6} y={lab + i * cell + cell / 2 + 3} fontSize={10} textAnchor="end" fill={i === r ? "var(--primary)" : "var(--fg-muted)"} fontWeight={i === r ? 600 : 400}>{t}</text>
              {weights[i].map((w, j) => (
                <rect key={j} x={lab + j * cell} y={lab + i * cell} width={cell - 1.5} height={cell - 1.5} rx={3} fill={`rgba(167,139,250,${0.04 + w * 0.96})`} stroke={i === r ? "var(--primary)" : "none"}>
                  <title>{`${t} → ${tokens[j]}: ${(w * 100).toFixed(1)}%`}</title>
                </rect>
              ))}
            </g>
          ))}
        </svg>
      </div>
    </VizFrame>
  );
}
