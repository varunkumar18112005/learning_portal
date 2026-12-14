import { Bot, Brain, Calculator, CheckCircle2, Database, Ruler, Wrench } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Segmented, VizButton, VizFrame } from "./common";
import { buildIndex, chunkDocs } from "./corpus";

/*
 * A deterministic ReAct-style agent so every step of the loop is inspectable.
 * The planner is rule-based (it pattern-matches the task); in production an LLM
 * chooses each action from the tool schemas. The tools themselves really execute.
 */
type Step = { kind: "thought" | "action" | "observation" | "final"; text: string; tool?: string; input?: string };

function safeCalc(expr: string): string {
  if (!/^[\d\s+\-*/().^%e]+$/i.test(expr)) return "Error: only arithmetic is allowed";
  try {
    const tokens = expr.replace(/\^/g, "**");
    // eslint-disable-next-line no-new-func
    const v = Function(`"use strict"; return (${tokens});`)();
    return Number.isFinite(v) ? String(Math.round(v * 1e6) / 1e6) : "Error: not a finite number";
  } catch {
    return "Error: could not parse expression";
  }
}

const UNITS: Record<string, number> = { gb: 1e9, mb: 1e6, kb: 1e3, tb: 1e12, b: 1 };

const TOOLS = [
  { name: "search_kb", icon: Database, desc: "search_kb(query) → top passages from the course knowledge base" },
  { name: "calculator", icon: Calculator, desc: "calculator(expression) → numeric result" },
  { name: "convert_bytes", icon: Ruler, desc: "convert_bytes(value, from, to) → converted value" },
];

const TASKS = [
  "How many GB do 7 billion parameters need in fp16, and what is LoRA?",
  "What is recall and what is it if TP = 45 and FN = 15?",
  "Explain data drift and how to detect it",
  "What is 3.2e9 bytes in MB?",
];

function plan(task: string, kb: ReturnType<typeof buildIndex>): Step[] {
  const steps: Step[] = [];
  const t = task.toLowerCase();
  const search = (q: string) => {
    steps.push({ kind: "action", tool: "search_kb", input: q, text: `search_kb("${q}")` });
    const hits = kb.search(q, 2);
    steps.push({ kind: "observation", text: hits.map((h) => `• (${h.chunk.doc}) ${h.chunk.text}`).join("\n") || "No results" });
    return hits;
  };
  const params = t.match(/(\d+(?:\.\d+)?)\s*(billion|b)\s*param/);
  if (params) {
    const n = parseFloat(params[1]);
    const bytes = /fp32|float32/.test(t) ? 4 : /int8|8-bit/.test(t) ? 1 : /4-bit|int4/.test(t) ? 0.5 : 2;
    steps.push({ kind: "thought", text: `The user wants memory for ${n}B parameters. Each parameter takes ${bytes} bytes in this precision, so I need ${n}e9 × ${bytes} bytes, then convert to GB.` });
    const expr = `${n}e9 * ${bytes}`;
    steps.push({ kind: "action", tool: "calculator", input: expr, text: `calculator("${expr}")` });
    const r = safeCalc(expr);
    steps.push({ kind: "observation", text: r });
    steps.push({ kind: "action", tool: "convert_bytes", input: `${r}, b, gb`, text: `convert_bytes(${r}, "B", "GB")` });
    steps.push({ kind: "observation", text: `${Number(r) / 1e9} GB` });
  }
  const conv = t.match(/([\d.e]+)\s*(tb|gb|mb|kb|bytes|b)\s+in\s+(tb|gb|mb|kb|b)/);
  if (conv) {
    const from = conv[2] === "bytes" ? "b" : conv[2];
    steps.push({ kind: "thought", text: `This is a unit conversion from ${from.toUpperCase()} to ${conv[3].toUpperCase()}; the convert_bytes tool handles it exactly.` });
    steps.push({ kind: "action", tool: "convert_bytes", input: `${conv[1]}, ${from}, ${conv[3]}`, text: `convert_bytes(${conv[1]}, "${from.toUpperCase()}", "${conv[3].toUpperCase()}")` });
    steps.push({ kind: "observation", text: `${(parseFloat(conv[1]) * UNITS[from]) / UNITS[conv[3]]} ${conv[3].toUpperCase()}` });
  }
  const tp = t.match(/tp\s*=\s*(\d+)/), fn = t.match(/fn\s*=\s*(\d+)/), fp = t.match(/fp\s*=\s*(\d+)/);
  if (tp && (fn || fp)) {
    const isRecall = /recall/.test(t);
    const expr = isRecall ? `${tp[1]} / (${tp[1]} + ${fn?.[1] ?? 0})` : `${tp[1]} / (${tp[1]} + ${fp?.[1] ?? 0})`;
    steps.push({ kind: "thought", text: `I can compute ${isRecall ? "recall = TP / (TP + FN)" : "precision = TP / (TP + FP)"} with the calculator rather than doing arithmetic in my head.` });
    steps.push({ kind: "action", tool: "calculator", input: expr, text: `calculator("${expr}")` });
    steps.push({ kind: "observation", text: safeCalc(expr) });
  }
  const concepts = ["lora", "recall", "precision", "drift", "rag", "adam", "overfitting", "transformer", "attention", "gradient", "k-means", "docker"].filter((c) => t.includes(c));
  for (const c of concepts.slice(0, 2)) {
    steps.push({ kind: "thought", text: `I should ground the explanation of "${c}" in the knowledge base instead of relying on memory.` });
    search(c === "drift" ? "data drift detect distribution" : c);
  }
  if (!steps.length) {
    steps.push({ kind: "thought", text: "No specific tool matches; I'll search the knowledge base with the whole question." });
    search(task);
  }
  // Compose final answer from observations.
  const obs = steps.filter((s) => s.kind === "observation").map((s) => s.text);
  steps.push({ kind: "thought", text: "I have enough information. I'll combine the tool results into a concise answer and cite what came from the knowledge base." });
  steps.push({ kind: "final", text: obs.map((o) => o.split("\n")[0].replace(/^• /, "")).join("\n\n") });
  return steps;
}

const KIND_META = {
  thought: { icon: Brain, label: "Thought", cls: "border-accent/40 bg-accent-soft" },
  action: { icon: Wrench, label: "Action", cls: "border-primary/40 bg-primary-soft" },
  observation: { icon: Database, label: "Observation", cls: "border-border bg-surface-2" },
  final: { icon: CheckCircle2, label: "Final answer", cls: "border-success/40 bg-success-soft" },
};

export default function AgentViz() {
  const kb = useMemo(() => buildIndex(chunkDocs(45, 10)), []);
  const [task, setTask] = useState(TASKS[0]);
  const [shown, setShown] = useState(0);
  const steps = useMemo(() => plan(task, kb), [task, kb]);
  useEffect(() => setShown(0), [task]);

  return (
    <VizFrame
      title="Tool-using AI agent (ReAct loop)"
      subtitle="Reason → choose a tool → observe the result → repeat → answer"
      controls={
        <>
          <Segmented label="Task" value={task} onChange={setTask} options={TASKS.map((t, i) => ({ value: t, label: `Task ${i + 1}` }))} />
          <textarea value={task} onChange={(e) => setTask(e.target.value)} rows={3} className="w-full rounded-md border border-border bg-bg-elev p-2 text-xs text-fg" aria-label="Agent task" />
          <div className="flex gap-2">
            <VizButton primary onClick={() => setShown((s) => Math.min(s + 1, steps.length))} disabled={shown >= steps.length}>Next step</VizButton>
            <VizButton onClick={() => setShown(steps.length)}>Run all</VizButton>
            <VizButton onClick={() => setShown(0)}>Reset</VizButton>
          </div>
          <div className="space-y-1.5">
            <div className="text-xs font-medium text-fg">Tools available to the agent</div>
            {TOOLS.map((tl) => (
              <div key={tl.name} className="flex items-start gap-2 text-[11px] text-muted"><tl.icon className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" /><code className="font-mono">{tl.desc}</code></div>
            ))}
          </div>
        </>
      }
      footer="Planner: deterministic rules, so the loop is reproducible for study. In a real agent the LLM reads the tool schemas and decides each action; the harness executes the tool and feeds the observation back. Tools here really run (calculator, unit conversion, TF-IDF search)."
    >
      <div className="mb-3 flex items-start gap-2 rounded-lg border border-border bg-bg-elev p-3 text-sm">
        <Bot className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
        <span className="text-fg">{task}</span>
      </div>
      <ol className="space-y-2">
        {steps.slice(0, shown).map((s, i) => {
          const M = KIND_META[s.kind];
          return (
            <li key={i} className={`rounded-lg border p-3 ${M.cls}`}>
              <div className="mb-1 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted"><M.icon className="h-3.5 w-3.5" />{M.label} {i + 1}</div>
              <pre className="whitespace-pre-wrap font-sans text-xs text-fg">{s.kind === "action" ? <code className="font-mono">{s.text}</code> : s.text}</pre>
            </li>
          );
        })}
        {shown === 0 && <li className="rounded-lg border border-dashed border-border p-4 text-center text-xs text-muted">Press “Next step” to watch the agent loop.</li>}
      </ol>
    </VizFrame>
  );
}
