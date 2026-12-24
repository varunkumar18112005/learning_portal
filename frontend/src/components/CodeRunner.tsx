import { python } from "@codemirror/lang-python";
import { sql as sqlLang } from "@codemirror/lang-sql";
import { oneDark } from "@codemirror/theme-one-dark";
import CodeMirror, { EditorView } from "@uiw/react-codemirror";
import { Check, Copy, Info, Play, RotateCcw } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui";
import { runPython, type PyRunResult } from "@/lib/runner";
import { cn } from "@/lib/utils";

const UNSUPPORTED = /^\s*(import|from)\s+(torch|tensorflow|keras|transformers|cv2|xgboost|lightgbm|catboost|fastapi|flask|mlflow|langchain\w*|langgraph|llama_index|anthropic|openai|sentence_transformers|faiss|chromadb|shap|lime|docker|kubernetes|requests|httpx|boto3|uvicorn|seaborn|plotly|pyspark|great_expectations|dvc|onnx|onnxruntime|kafka|airflow|prefect|spacy|gensim|ultralytics|peft|datasets|trl|bitsandbytes|vllm|ray|librosa|soundfile|psutil|redis|qdrant_client|pinecone|weaviate|mcp|tiktoken|evaluate)\b/m;

const STATUS_TEXT: Record<string, string> = {
  "loading-runtime": "Starting Python (first run downloads ~10 MB)…",
  "loading-packages": "Loading packages…",
  running: "Running…",
};

export function OutputPanel({ result }: { result: PyRunResult }) {
  const text = result.output.map((o) => o.text).join("\n");
  return (
    <div className="border-t border-white/10 bg-black/40 px-4 py-3 font-mono text-xs text-slate-200">
      <div className="mb-1 flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-500">
        <span>Output</span>
        {!result.timedOut && <span>{result.ms} ms · executed in browser sandbox</span>}
      </div>
      {text && <pre className="whitespace-pre-wrap break-words">{text}</pre>}
      {result.error && <pre className="mt-1 whitespace-pre-wrap break-words text-red-300">{result.error}</pre>}
      {!text && !result.error && result.figures.length === 0 && <span className="text-slate-500">(no output)</span>}
      {result.figures.map((f, i) => (
        <img key={i} src={`data:image/png;base64,${f}`} alt={`Figure ${i + 1}`} className="mt-2 max-w-full rounded bg-white" />
      ))}
    </div>
  );
}

/** Editable, runnable code block used inside lessons. */
export function CodeRunner({ code: initial, language = "python", runnable = true }: { code: string; language?: string; runnable?: boolean }) {
  const [code, setCode] = useState(initial);
  const [result, setResult] = useState<PyRunResult | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  // "pysnippet" = an illustrative Python fragment: highlighted, but not runnable.
  const isSnippet = language === "pysnippet";
  const isPython = language === "python" || language === "py" || isSnippet;
  const needsLocal = isPython && !isSnippet && UNSUPPORTED.test(code);
  const canRun = runnable && isPython && !isSnippet && !needsLocal;

  // "output" = the real result of the program just above it.
  if (language === "output") {
    return (
      <div className="not-prose -mt-2 mb-5 rounded-xl border border-border bg-surface-2 px-4 py-3">
        <div className="mb-1 text-xs font-medium text-muted">Output</div>
        <pre className="overflow-x-auto whitespace-pre font-mono text-xs leading-relaxed">{initial}</pre>
      </div>
    );
  }

  const run = async () => {
    setResult(null);
    const r = await runPython(code, { onStatus: setStatus });
    setStatus(null);
    setResult(r);
  };

  return (
    <div className="not-prose my-4 overflow-hidden rounded-xl border border-border bg-code">
      <div className="flex items-center justify-between border-b border-white/10 px-3 py-1.5">
        <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">{isSnippet ? "python · example" : language}</span>
        <div className="flex items-center gap-1">
          {code !== initial && (
            <button className="rounded p-1 text-slate-400 hover:text-white cursor-pointer" title="Reset code" onClick={() => setCode(initial)}>
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          )}
          <button
            className="rounded p-1 text-slate-400 hover:text-white cursor-pointer"
            title="Copy"
            onClick={() => {
              navigator.clipboard.writeText(code);
              setCopied(true);
              setTimeout(() => setCopied(false), 1200);
            }}
          >
            {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          </button>
          {canRun && (
            <Button size="sm" className="ml-1 h-7" onClick={run} loading={!!status}>
              {!status && <Play className="h-3 w-3" />}
              {status ? STATUS_TEXT[status] ?? "Running…" : "Run"}
            </Button>
          )}
        </div>
      </div>
      <CodeMirror
        value={code}
        onChange={setCode}
        theme={oneDark}
        extensions={[EditorView.lineWrapping, ...(language === "sql" ? [sqlLang()] : isPython ? [python()] : [])]}
        editable={runnable && !isSnippet}
        basicSetup={{ lineNumbers: true, foldGutter: false, highlightActiveLine: false }}
        className={cn("[&_.cm-editor]:!bg-transparent [&_.cm-gutters]:!bg-transparent")}
      />
      {needsLocal && runnable && (
        <div className="flex items-start gap-2 border-t border-white/10 px-4 py-2 text-xs text-slate-400">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>This program needs a library that the browser does not have. Copy it and run it on your computer.</span>
        </div>
      )}
      {result && <OutputPanel result={result} />}
    </div>
  );
}
