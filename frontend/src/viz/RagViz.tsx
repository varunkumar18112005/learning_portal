import { ArrowRight, Database, FileText, MessageSquare, Search, Sparkles } from "lucide-react";
import { useMemo, useState } from "react";
import { Readout, Slider, VizFrame, fmt } from "./common";
import { buildIndex, chunkDocs } from "./corpus";

const STAGES = [
  { icon: FileText, label: "Chunk" },
  { icon: Database, label: "Embed & index" },
  { icon: Search, label: "Retrieve top-k" },
  { icon: MessageSquare, label: "Build prompt" },
  { icon: Sparkles, label: "Generate" },
];

export default function RagViz() {
  const [size, setSize] = useState(40);
  const [overlap, setOverlap] = useState(10);
  const [k, setK] = useState(3);
  const [query, setQuery] = useState("Why does a large learning rate make training diverge?");
  const chunks = useMemo(() => chunkDocs(size, Math.min(overlap, size - 5)), [size, overlap]);
  const index = useMemo(() => buildIndex(chunks), [chunks]);
  const hits = useMemo(() => index.search(query, k), [index, query, k]);
  const prompt = `Answer the question using only the context. Cite sources as [n]. If the context is insufficient, say so.\n\n${hits.map((h, i) => `[${i + 1}] (${h.chunk.doc}) ${h.chunk.text}`).join("\n\n")}\n\nQuestion: ${query}`;

  return (
    <VizFrame
      title="RAG pipeline"
      subtitle={`${chunks.length} chunks from 10 documents · TF-IDF vectors · cosine similarity`}
      controls={
        <>
          <Slider label="Chunk size (words)" value={size} min={10} max={80} step={5} onChange={setSize} />
          <Slider label="Chunk overlap (words)" value={overlap} min={0} max={30} step={1} onChange={setOverlap} />
          <Slider label="Top-k retrieved" value={k} min={1} max={6} step={1} onChange={setK} />
          <Readout items={[["Chunks indexed", chunks.length], ["Query terms", index.queryTerms(query).join(", ") || "—"], ["Best score", hits[0] ? fmt(hits[0].score, 3) : "—"]]} />
          <p className="text-xs text-muted">Small chunks are precise but lose context; large chunks carry context but dilute the match. Overlap prevents answers being split across a boundary.</p>
        </>
      }
    >
      <div className="mb-3 flex flex-wrap items-center gap-1.5 text-xs">
        {STAGES.map((s, i) => (
          <span key={s.label} className="flex items-center gap-1.5">
            <span className="flex items-center gap-1 rounded-md border border-border bg-surface-2 px-2 py-1 text-fg"><s.icon className="h-3.5 w-3.5 text-primary" />{s.label}</span>
            {i < STAGES.length - 1 && <ArrowRight className="h-3 w-3 text-subtle" />}
          </span>
        ))}
      </div>
      <input value={query} onChange={(e) => setQuery(e.target.value)} className="mb-3 h-10 w-full rounded-lg border border-border bg-bg-elev px-3 text-sm text-fg focus:border-primary focus:outline-none" placeholder="Ask a question about the corpus…" aria-label="RAG query" />
      <div className="space-y-2">
        {hits.map((h, i) => (
          <div key={h.chunk.id} className="rounded-lg border border-border bg-bg-elev p-3">
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-fg">[{i + 1}] {h.chunk.doc} <span className="font-mono text-subtle">{h.chunk.id}</span></span>
              <span className="font-mono text-primary">cos = {fmt(h.score, 3)}</span>
            </div>
            <div className="mb-1 h-1 overflow-hidden rounded bg-surface-2"><div className="h-full bg-primary" style={{ width: `${Math.min(100, h.score * 100)}%` }} /></div>
            <p className="text-xs text-muted">{h.chunk.text}</p>
            {h.matched.length > 0 && <p className="mt-1 text-[10px] text-subtle">matched terms: {h.matched.join(", ")}</p>}
          </div>
        ))}
      </div>
      <details className="mt-3 rounded-lg border border-border bg-bg-elev p-3 text-xs">
        <summary className="cursor-pointer font-medium text-fg">Assembled prompt (what an LLM would receive)</summary>
        <pre className="mt-2 whitespace-pre-wrap font-mono text-[11px] text-muted">{prompt}</pre>
      </details>
      <p className="mt-3 rounded-lg bg-surface-2 p-3 text-xs text-muted">In a real application this assembled prompt is sent to an LLM, which writes the answer using only these retrieved chunks. Everything above (chunking, indexing, retrieval) runs live in your browser.</p>
    </VizFrame>
  );
}
