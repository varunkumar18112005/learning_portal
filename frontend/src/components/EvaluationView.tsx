import { CheckCircle2, CircleAlert } from "lucide-react";
import { Markdown } from "@/components/Markdown";
import type { Evaluation } from "@/lib/types";
import { cn } from "@/lib/utils";

export function EvaluationView({ e, showModel = true }: { e: Evaluation; showModel?: boolean }) {
  const tone = e.score >= 8 ? "text-success" : e.score >= 5 ? "text-warning" : "text-danger";
  return (
    <div className="space-y-3">
      <div className="flex items-baseline gap-3">
        <span className={cn("text-3xl font-semibold tabular-nums", tone)}>{e.score}<span className="text-base text-subtle">/10</span></span>
        <span className="text-xs text-subtle">Scored by checking which key points your answer covers</span>
      </div>
      {e.feedback && <p className="text-sm text-muted">{e.feedback}</p>}
      <div className="grid gap-3 md:grid-cols-2">
        {e.strengths.length > 0 && (
          <div className="rounded-lg bg-success-soft p-3">
            <div className="mb-1 text-xs font-semibold text-success">Covered</div>
            <ul className="space-y-1">{e.strengths.map((s, i) => <li key={i} className="flex gap-1.5 text-sm"><CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-success" />{s}</li>)}</ul>
          </div>
        )}
        {e.missing.length > 0 && (
          <div className="rounded-lg bg-danger-soft p-3">
            <div className="mb-1 text-xs font-semibold text-danger">Missing or weak</div>
            <ul className="space-y-1">{e.missing.map((s, i) => <li key={i} className="flex gap-1.5 text-sm"><CircleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-danger" />{s}</li>)}</ul>
          </div>
        )}
      </div>
      {showModel && e.model_answer && (
        <details className="rounded-lg border border-border p-3">
          <summary className="cursor-pointer text-sm font-medium">Model answer</summary>
          <div className="mt-2"><Markdown runnable={false}>{e.model_answer}</Markdown></div>
        </details>
      )}
    </div>
  );
}
