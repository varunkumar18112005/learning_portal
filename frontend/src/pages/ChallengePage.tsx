import { python } from "@codemirror/lang-python";
import { sql } from "@codemirror/lang-sql";
import { oneDark } from "@codemirror/theme-one-dark";
import CodeMirror from "@uiw/react-codemirror";
import { CheckCircle2, Lightbulb, Play, RotateCcw, Send, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { OutputPanel } from "@/components/CodeRunner";
import { Markdown } from "@/components/Markdown";
import { Badge, Button, ErrorState, PageLoader, Tabs } from "@/components/ui";
import { useTheme } from "@/context/ThemeContext";
import { useApi } from "@/hooks";
import { api } from "@/lib/api";
import { runPython, runSql, type PyRunResult, type SqlRunResult } from "@/lib/runner";
import type { Challenge } from "@/lib/types";
import { DIFFICULTY_COLORS, cn, relativeTime } from "@/lib/utils";

type Panel = "problem" | "hints" | "solution" | "submissions";
const STATUS_TEXT: Record<string, string> = { "loading-runtime": "Starting Python…", "loading-packages": "Loading packages…", running: "Running…" };

function normRow(r: unknown[]) {
  return r.map((v) => (typeof v === "number" ? Math.round(v * 1e4) / 1e4 : v));
}
function sameRows(got: unknown[][], expected: unknown[][], ordered: boolean) {
  if (got.length !== expected.length) return false;
  const a = got.map((r) => JSON.stringify(normRow(r)));
  const b = expected.map((r) => JSON.stringify(normRow(r)));
  if (!ordered) { a.sort(); b.sort(); }
  return a.every((x, i) => x === b[i]);
}

export default function ChallengePage() {
  const { slug } = useParams();
  const { data: c, error, loading, reload, setData } = useApi<Challenge>(`/api/challenges/${slug}`);
  const { theme } = useTheme();
  const [code, setCode] = useState("");
  const [panel, setPanel] = useState<Panel>("problem");
  const [hintsShown, setHintsShown] = useState(0);
  const [status, setStatus] = useState<string | null>(null);
  const [py, setPy] = useState<PyRunResult | null>(null);
  const [sq, setSq] = useState<SqlRunResult | null>(null);
  const [verdict, setVerdict] = useState<{ status: string; passed: number; total: number } | null>(null);
  const storageKey = `code:${slug}`;

  useEffect(() => {
    if (c) setCode(localStorage.getItem(storageKey) ?? c.starter);
  }, [c, storageKey]);
  useEffect(() => {
    if (c && code) localStorage.setItem(storageKey, code);
  }, [code, c, storageKey]);

  if (loading) return <PageLoader />;
  if (error || !c) return <ErrorState message={error ?? "Challenge not found"} onRetry={reload} />;
  const isSql = c.language === "sql";
  const ordered = /order\s+by/i.test(c.solution);

  async function execute(submit: boolean) {
    if (!c) return;
    setVerdict(null);
    let passed = 0, total = 1, st: "accepted" | "failed" | "error" | "timeout";
    if (isSql) {
      setStatus("running");
      const r = await runSql(c.setup ?? "", code);
      setSq(r); setStatus(null);
      total = 1;
      if (r.timedOut) st = "timeout";
      else if (r.error) st = "error";
      else { passed = sameRows(r.rows, c.expected_rows ?? [], ordered) ? 1 : 0; st = passed ? "accepted" : "failed"; }
    } else {
      const r = await runPython(code, { tests: c.tests, setup: c.setup, onStatus: setStatus });
      setPy(r); setStatus(null);
      total = c.tests.length || 1;
      passed = r.tests?.filter((t) => t.passed).length ?? 0;
      st = r.timedOut ? "timeout" : r.error ? "error" : passed === total ? "accepted" : "failed";
    }
    setVerdict({ status: st, passed, total });
    if (submit) {
      const res = await api.post<{ status: string }>(`/api/challenges/${c.slug}/submissions`, { code, passed, total, status: st });
      setData((d) => d && { ...d, submissions: [{ passed, total, status: res.status, created_at: new Date().toISOString(), code }, ...d.submissions] });
    }
  }

  return (
    <div className="-mx-4 -my-6 grid min-h-[calc(100vh-56px)] lg:grid-cols-2 lg:divide-x lg:divide-border sm:-mx-6 lg:-mx-8">
      <div className="min-w-0 overflow-y-auto px-5 py-5 lg:max-h-[calc(100vh-56px)]">
        <div className="mb-1 text-xs text-muted"><Link to="/coding" className="hover:text-fg">Coding Lab</Link> / {c.category}</div>
        <h1 className="text-xl font-semibold text-fg">{c.title}</h1>
        <div className="mt-2 flex flex-wrap gap-1.5">
          <Badge className={cn(DIFFICULTY_COLORS[c.difficulty])}>{c.difficulty}</Badge>
          <Badge className="bg-surface-2 font-mono normal-case text-subtle">{c.language}</Badge>
          {c.tags.map((t) => <Badge key={t} className="bg-surface-2 normal-case text-subtle">{t}</Badge>)}
          {c.topic && <Link to={`/learn/topic/${c.topic}`}><Badge className="bg-primary-soft normal-case text-primary">lesson: {c.topic}</Badge></Link>}
        </div>
        <Tabs className="mt-4" value={panel} onChange={setPanel} items={[{ value: "problem", label: "Problem" }, { value: "hints", label: `Hints (${c.hints.length})` }, { value: "solution", label: "Solution" }, { value: "submissions", label: `Submissions (${c.submissions.length})` }]} />
        <div className="mt-4">
          {panel === "problem" && (
            <div className="space-y-4">
              <Markdown runnable={false}>{c.description}</Markdown>
              {c.examples.map((ex, i) => (
                <div key={i} className="rounded-lg border border-border bg-surface p-3 font-mono text-xs">
                  <div className="mb-1 font-sans text-[11px] font-semibold uppercase tracking-wider text-subtle">Example {i + 1}</div>
                  <div><span className="text-subtle">Input: </span><span className="whitespace-pre-wrap">{ex.input}</span></div>
                  <div><span className="text-subtle">Output: </span><span className="whitespace-pre-wrap">{ex.output}</span></div>
                  {ex.explanation && <div className="mt-1 font-sans text-muted">{ex.explanation}</div>}
                </div>
              ))}
              {c.constraints.length > 0 && (
                <div><div className="mb-1 text-xs font-semibold uppercase tracking-wider text-subtle">Constraints</div>
                  <ul className="list-disc space-y-1 pl-5 text-sm text-muted">{c.constraints.map((x, i) => <li key={i}>{x}</li>)}</ul></div>
              )}
              {isSql && c.setup && (
                <details className="rounded-lg border border-border p-3">
                  <summary className="cursor-pointer text-sm font-medium">Schema &amp; sample data</summary>
                  <pre className="mt-2 overflow-x-auto text-xs text-muted">{c.setup}</pre>
                </details>
              )}
              {!isSql && c.tests.length > 0 && <p className="text-xs text-subtle">{c.tests.length} tests run against your code when you press Run or Submit.</p>}
            </div>
          )}
          {panel === "hints" && (
            <div className="space-y-3">
              {c.hints.slice(0, hintsShown).map((h, i) => <div key={i} className="flex gap-2 rounded-lg bg-warning-soft p-3 text-sm"><Lightbulb className="h-4 w-4 shrink-0 text-warning" /><span>{h}</span></div>)}
              {hintsShown < c.hints.length ? <Button variant="secondary" size="sm" onClick={() => setHintsShown(hintsShown + 1)}>Reveal hint {hintsShown + 1}</Button> : <p className="text-xs text-muted">All hints shown.</p>}
            </div>
          )}
          {panel === "solution" && <SolutionPanel c={c} />}
          {panel === "submissions" && (
            <div className="space-y-2">
              {c.submissions.length === 0 && <p className="text-sm text-muted">No submissions yet.</p>}
              {c.submissions.map((s, i) => (
                <div key={i} className="flex items-center gap-3 rounded-lg border border-border px-3 py-2 text-sm">
                  {s.status === "accepted" ? <CheckCircle2 className="h-4 w-4 text-success" /> : <XCircle className="h-4 w-4 text-danger" />}
                  <span className="capitalize">{s.status}</span>
                  <span className="text-xs text-muted">{s.passed}/{s.total} passed</span>
                  <span className="ml-auto text-xs text-subtle">{relativeTime(s.created_at)}</span>
                  <button className="text-xs text-primary hover:underline" onClick={() => setCode(s.code)}>Load</button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="flex min-w-0 flex-col lg:max-h-[calc(100vh-56px)]">
        <div className="flex items-center gap-2 border-b border-border px-3 py-2">
          <span className="font-mono text-xs text-subtle">{isSql ? "query.sql" : "solution.py"}</span>
          <div className="ml-auto flex gap-2">
            <Button size="sm" variant="ghost" onClick={() => { if (confirm("Reset to the starter code?")) setCode(c.starter); }}><RotateCcw className="h-3.5 w-3.5" /> Reset</Button>
            <Button size="sm" variant="secondary" onClick={() => execute(false)} loading={!!status}>{!status && <Play className="h-3.5 w-3.5" />}{status ? STATUS_TEXT[status] : "Run"}</Button>
            <Button size="sm" onClick={() => execute(true)} disabled={!!status}><Send className="h-3.5 w-3.5" /> Submit</Button>
          </div>
        </div>
        <div className="min-h-[300px] flex-1 overflow-auto">
          <CodeMirror value={code} onChange={setCode} theme={theme === "dark" ? oneDark : "light"} extensions={[isSql ? sql() : python()]} height="100%" className="h-full text-sm" basicSetup={{ tabSize: 4 }} />
        </div>
        <div className="max-h-[45vh] overflow-y-auto border-t border-border p-3">
          {verdict && (
            <div className={cn("mb-3 flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium", verdict.status === "accepted" ? "bg-success-soft text-success" : "bg-danger-soft text-danger")}>
              {verdict.status === "accepted" ? <CheckCircle2 className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
              {verdict.status === "accepted" ? "Accepted" : verdict.status === "timeout" ? "Time limit exceeded" : verdict.status === "error" ? "Runtime error" : "Wrong answer"} — {verdict.passed}/{verdict.total} tests passed
            </div>
          )}
          {!isSql && py && (
            <>
              {py.tests && (
                <div className="mb-3 space-y-1">
                  {py.tests.map((t, i) => (
                    <div key={i} className="rounded-md bg-surface-2 px-3 py-1.5 font-mono text-xs">
                      <span className={t.passed ? "text-success" : "text-danger"}>{t.passed ? "✓" : "✗"}</span> {t.name}
                      {!t.passed && (t.error ? <div className="mt-1 text-danger">{t.error}</div> : <div className="mt-1 text-muted">expected {t.expected}, got {t.got}</div>)}
                    </div>
                  ))}
                </div>
              )}
              <OutputPanel result={py} />
            </>
          )}
          {isSql && sq && <SqlResult r={sq} expected={c.expected_rows} />}
          {!verdict && !py && !sq && <p className="text-xs text-subtle">Run your code to see output and test results here.</p>}
        </div>
      </div>
    </div>
  );
}

function SolutionPanel({ c }: { c: Challenge }) {
  const [show, setShow] = useState(false);
  if (!show) return (
    <div className="rounded-lg border border-border p-4 text-sm text-muted">
      Try the hints first — reading a solution before struggling with the problem removes most of the learning.
      <div className="mt-3"><Button size="sm" variant="secondary" onClick={() => setShow(true)}>Show solution</Button></div>
    </div>
  );
  return (
    <div className="space-y-4">
      <Markdown runnable={false}>{"```" + c.language + "\n" + c.solution + "\n```"}</Markdown>
      <Markdown runnable={false}>{c.explanation}</Markdown>
    </div>
  );
}

function SqlResult({ r, expected }: { r: SqlRunResult; expected?: unknown[][] }) {
  if (r.error) return <pre className="whitespace-pre-wrap rounded-md bg-danger-soft p-3 text-xs text-danger">{r.error}</pre>;
  return (
    <div className="space-y-3">
      <div className="text-xs text-subtle">{r.rows.length} rows · {r.ms} ms</div>
      <ResultTable columns={r.columns} rows={r.rows} />
      {expected && (
        <details><summary className="cursor-pointer text-xs text-muted">Expected output ({expected.length} rows)</summary><ResultTable columns={r.columns.length === expected[0]?.length ? r.columns : []} rows={expected} /></details>
      )}
    </div>
  );
}

function ResultTable({ columns, rows }: { columns: string[]; rows: unknown[][] }) {
  return (
    <div className="overflow-x-auto rounded-md border border-border">
      <table className="w-full text-xs">
        {columns.length > 0 && <thead className="bg-surface-2"><tr>{columns.map((c) => <th key={c} className="px-2 py-1 text-left font-medium">{c}</th>)}</tr></thead>}
        <tbody>{rows.slice(0, 100).map((row, i) => <tr key={i} className="border-t border-border">{row.map((v, j) => <td key={j} className="px-2 py-1 font-mono">{v === null ? "NULL" : String(v)}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}
