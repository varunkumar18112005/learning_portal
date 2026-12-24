import { CheckCircle2, CircleDashed, Clock, FileText } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { Badge, Card, ErrorState, PageHeader, PageLoader, Progress } from "@/components/ui";
import { useApi } from "@/hooks";
import type { ModuleSummary } from "@/lib/types";
import { MASTERY_META } from "@/lib/utils";

export default function ModulePage() {
  const { slug } = useParams();
  const { data, error, loading, reload } = useApi<ModuleSummary[]>("/api/modules?track=all");
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load module"} onRetry={reload} />;
  const m = data.find((x) => x.slug === slug);
  if (!m) return <ErrorState message="Module not found" />;

  return (
    <div className="mx-auto max-w-4xl">
      <div className="mb-3 text-sm text-muted"><Link to="/learn" className="hover:text-fg">Lessons</Link> / {m.title}</div>
      <PageHeader title={m.title} description={m.description} />
      <div className="mb-8 flex items-center gap-4 text-sm text-muted"><Progress value={m.progress} className="max-w-xs" /><span className="tabular-nums">{Math.round(m.progress)}% done</span></div>
      {m.lesson_count === 0 && <Card className="p-6 text-muted">Lessons for this module are being written and will appear here when ready.</Card>}
      <div className="space-y-8">
        {m.chapters.map((ch) => {
          const topics = ch.topics.filter((t) => t.has_lesson);
          if (!topics.length) return null;
          return (
            <div key={ch.title}>
              <h2 className="mb-3 text-base font-semibold text-fg">{ch.title}</h2>
              <Card className="divide-y divide-border">
                {topics.map((t) => {
                  const meta = MASTERY_META[t.mastery];
                  return (
                    <Link key={t.slug} to={`/learn/topic/${t.slug}`} className="flex items-center gap-3 px-5 py-3.5 hover:bg-surface-2">
                      {t.mastery === "mastered" || t.mastery === "proficient" ? <CheckCircle2 className="h-4 w-4 shrink-0" style={{ color: meta.color }} /> : t.has_lesson ? <FileText className="h-4 w-4 shrink-0 text-primary" /> : <CircleDashed className="h-4 w-4 shrink-0 text-subtle" />}
                      <div className="min-w-0 flex-1">
                        <div className="text-[15px] text-fg">{t.title}</div>
                      </div>
                      {t.has_lesson ? (
                        <>
                          <span className="hidden items-center gap-1 text-sm text-muted sm:flex"><Clock className="h-3.5 w-3.5" />{t.minutes} min</span>
                          {t.mastery !== "not_started" && <Badge style={{ background: meta.soft, color: meta.color }}>{meta.label}</Badge>}
                        </>
                      ) : (
                        <Badge className="bg-surface-2 text-subtle">outline</Badge>
                      )}
                    </Link>
                  );
                })}
              </Card>
            </div>
          );
        })}
      </div>
    </div>
  );
}
