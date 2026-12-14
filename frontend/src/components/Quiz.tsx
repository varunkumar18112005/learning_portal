import { CheckCircle2, RotateCcw, XCircle } from "lucide-react";
import { useState } from "react";
import { Markdown } from "@/components/Markdown";
import { Badge, Button, ErrorState, Input, PageLoader } from "@/components/ui";
import { useApi } from "@/hooks";
import { api } from "@/lib/api";
import type { QuizQuestion, QuizResult } from "@/lib/types";
import { MASTERY_META, cn, formatDate } from "@/lib/utils";

interface QuizData {
  title: string;
  questions: QuizQuestion[];
  attempts: { score: number; correct: number; total: number; created_at: string }[];
}

export function Quiz({ slug, onResult }: { slug: string; onResult?: (r: QuizResult) => void }) {
  const { data, error, loading, reload } = useApi<QuizData>(`/api/topics/${slug}/quiz`);
  const [answers, setAnswers] = useState<Record<number, string | number>>({});
  const [result, setResult] = useState<QuizResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load quiz"} onRetry={reload} />;

  const submit = async () => {
    setBusy(true);
    setSubmitError(null);
    try {
      const r = await api.post<QuizResult>(`/api/topics/${slug}/quiz`, { answers });
      setResult(r);
      onResult?.(r);
      reload();
    } catch (e) {
      setSubmitError(e instanceof Error ? e.message : "Submission failed");
    } finally {
      setBusy(false);
    }
  };
  const answered = data.questions.filter((q) => answers[q.id] !== undefined && answers[q.id] !== "").length;
  const byId = Object.fromEntries((result?.results ?? []).map((r) => [r.id, r]));

  return (
    <div className="space-y-4">
      {result && (
        <div className={cn("rounded-xl border p-4", result.score >= 0.7 ? "border-success/40 bg-success-soft" : "border-warning/40 bg-warning-soft")}>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-lg font-semibold text-fg">{Math.round(result.score * 100)}% · {result.correct}/{result.total} correct</div>
              <div className="text-sm text-muted">
                Mastery is now <span style={{ color: MASTERY_META[result.mastery].color }} className="font-medium">{MASTERY_META[result.mastery].label}</span> (evidence score {result.mastery_score}).
                {result.score < 0.7
                  ? " Revise the explanations below and try again — 70% is needed for Proficient."
                  : result.mastery === "practicing"
                    ? " Finish reading the lesson and mark it complete to count this toward Proficient."
                    : result.mastery !== "mastered" ? " Score 90%+ on two consecutive attempts to reach Mastered." : ""}
              </div>
            </div>
            <Button variant="secondary" size="sm" onClick={() => { setResult(null); setAnswers({}); }}>
              <RotateCcw className="h-3.5 w-3.5" /> Retake
            </Button>
          </div>
        </div>
      )}
      {data.questions.map((q, i) => {
        const r = byId[q.id];
        return (
          <div key={q.id} className={cn("rounded-xl border bg-bg-elev p-4", r ? (r.correct ? "border-success/40" : "border-danger/40") : "border-border")}>
            <div className="mb-3 flex items-start gap-2">
              <span className="mt-0.5 text-xs font-semibold text-subtle">Q{i + 1}</span>
              <div className="flex-1 text-sm text-fg"><Markdown runnable={false}>{q.prompt}</Markdown></div>
              {r && (r.correct ? <CheckCircle2 className="h-5 w-5 text-success" /> : <XCircle className="h-5 w-5 text-danger" />)}
            </div>
            {q.kind === "mcq" ? (
              <div className="grid gap-2 sm:grid-cols-2">
                {q.options.map((o, j) => (
                  <button
                    key={j}
                    disabled={!!result}
                    onClick={() => setAnswers((a) => ({ ...a, [q.id]: j }))}
                    className={cn(
                      "rounded-lg border px-3 py-2 text-left text-sm transition-colors cursor-pointer disabled:cursor-default",
                      answers[q.id] === j ? "border-primary bg-primary-soft text-fg" : "border-border text-muted hover:border-border-strong hover:text-fg",
                      r && String(r.expected) === o && "border-success bg-success-soft text-fg",
                    )}
                  >
                    <span className="mr-2 font-mono text-xs text-subtle">{String.fromCharCode(65 + j)}</span>
                    {o}
                  </button>
                ))}
              </div>
            ) : (
              <Input
                disabled={!!result}
                type={q.kind === "numeric" ? "number" : "text"}
                step="any"
                placeholder={q.kind === "numeric" ? "Enter a number" : "Your answer"}
                value={answers[q.id] ?? ""}
                onChange={(e) => { const v = e.target.value; setAnswers((a) => ({ ...a, [q.id]: v })); }}
                className="max-w-xs"
              />
            )}
            {r && (
              <div className="mt-3 rounded-lg bg-surface-2 p-3 text-sm">
                {!r.correct && <div className="mb-1 text-xs text-muted">Correct answer: <span className="font-medium text-fg">{String(r.expected)}</span></div>}
                <Markdown runnable={false}>{r.explanation}</Markdown>
              </div>
            )}
          </div>
        );
      })}
      {submitError && <p className="text-sm text-danger">{submitError}</p>}
      {!result && (
        <div className="flex items-center justify-between">
          <span className="text-xs text-muted">{answered}/{data.questions.length} answered</span>
          <Button onClick={submit} loading={busy} disabled={answered === 0}>Submit assessment</Button>
        </div>
      )}
      {data.attempts.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
          Previous attempts:
          {data.attempts.map((a, i) => (
            <Badge key={i} className={a.score >= 0.9 ? "bg-success-soft text-success" : a.score >= 0.7 ? "bg-primary-soft text-primary" : "bg-warning-soft text-warning"}>
              {Math.round(a.score * 100)}% · {formatDate(a.created_at)}
            </Badge>
          ))}
        </div>
      )}
    </div>
  );
}
