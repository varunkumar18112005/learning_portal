import { AlertTriangle, CalendarDays, CheckCircle2, ChevronDown, Circle, Clock, Target } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Button, Card, CardBody, CardHeader, ErrorState, Input, Label, PageHeader, PageLoader, Progress, Tabs } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";
import { useApi } from "@/hooks";
import { MASTERY_META, cn, formatDate } from "@/lib/utils";

interface Phase {
  slug: string; order: number; title: string; objectives: string[]; estimated: string; prerequisites: string[];
  assignments: string[]; mini_projects: string[]; assessment: string; completion_criteria: string[];
  start: string; end: string; weeks: number; status: string; current: boolean; behind: boolean; completion: number;
  remaining_hours: number; revision: { slug: string; title: string; best: number }[];
  topics: { slug: string; title: string; mastery: string; minutes: number }[];
}
interface RoadmapData {
  track: { key: string; title: string };
  schedule_months: number; weekly_goal_hours: number; start_date: string; finish_date: string; required_weekly_hours: number;
  phases: Phase[]; recommended: { slug: string; title: string; reason: string } | null;
}

export default function Roadmap() {
  const { data, error, loading, reload } = useApi<RoadmapData>("/api/roadmap");
  const { updateProfile } = useAuth();
  const [open, setOpen] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load roadmap"} onRetry={reload} />;

  async function save(patch: Record<string, unknown>) {
    setSaving(true);
    try { await updateProfile(patch); reload(); } finally { setSaving(false); }
  }
  const openSlug = open ?? data.phases.find((p) => p.current)?.slug ?? null;
  const pace = data.required_weekly_hours;
  const onPace = pace <= data.weekly_goal_hours;

  return (
    <div>
      <PageHeader title={`${data.track.title} roadmap`} description={`${data.phases.length} phases, finishing around ${formatDate(data.finish_date)}.`} />
      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader title="Your schedule" />
          <CardBody className="flex flex-wrap items-end gap-5">
            <div>
              <Label>Plan length</Label>
              <Tabs value={String(data.schedule_months) as "3" | "6" | "9" | "12"} onChange={(v) => save({ schedule_months: Number(v) })}
                items={[{ value: "3", label: "3 months" }, { value: "6", label: "6 months" }, { value: "9", label: "9 months" }, { value: "12", label: "12 months" }]} />
            </div>
            <div>
              <Label htmlFor="start">Start date</Label>
              <Input id="start" type="date" defaultValue={data.start_date} onBlur={(e) => e.target.value && e.target.value !== data.start_date && save({ start_date: e.target.value })} className="w-44" />
            </div>
            <div>
              <Label htmlFor="hours">Weekly goal (h)</Label>
              <Input id="hours" type="number" min={1} max={80} defaultValue={data.weekly_goal_hours} onBlur={(e) => Number(e.target.value) !== data.weekly_goal_hours && save({ weekly_goal_hours: Number(e.target.value) })} className="w-28" />
            </div>
            {saving && <span className="text-xs text-muted">Saving…</span>}
          </CardBody>
        </Card>
        <Card>
          <CardBody className="space-y-3">
            <div className="flex items-center gap-2 text-sm"><CalendarDays className="h-4 w-4 text-primary" /> Target finish <span className="ml-auto font-medium">{formatDate(data.finish_date)}</span></div>
            <div className="flex items-center gap-2 text-sm"><Clock className="h-4 w-4 text-accent" /> Required pace <span className="ml-auto font-medium">{pace} h/week</span></div>
            <div className={cn("rounded-lg px-3 py-2 text-xs", onPace ? "bg-success-soft text-success" : "bg-warning-soft text-warning")}>
              {onPace ? "Your weekly goal covers the remaining lesson time." : `Your remaining lessons need ${pace} h/week, above your ${data.weekly_goal_hours} h goal. Extend the plan or raise the goal.`}
            </div>
            {data.recommended && (
              <Link to={`/learn/topic/${data.recommended.slug}`} className="block rounded-lg border border-border p-3 hover:border-primary">
                <div className="text-[11px] uppercase tracking-wider text-primary">Next</div>
                <div className="text-sm font-medium">{data.recommended.title}</div>
                <div className="text-xs text-muted">{data.recommended.reason}</div>
              </Link>
            )}
          </CardBody>
        </Card>
      </div>

      <ol className="relative mt-6 space-y-3 border-l border-border pl-6">
        {data.phases.map((p) => {
          const isOpen = openSlug === p.slug;
          return (
            <li key={p.slug} className="relative">
              <span className={cn("absolute -left-[33px] top-4 flex h-4 w-4 items-center justify-center rounded-full", p.status === "completed" ? "bg-success" : p.current ? "bg-primary ring-4 ring-primary/20" : "bg-surface-2 border border-border")} />
              <Card className={cn(p.current && "border-primary/50")}>
                <button className="flex w-full items-center gap-3 px-5 py-4 text-left" onClick={() => setOpen(isOpen ? "__none" : p.slug)} aria-expanded={isOpen}>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-fg">{p.title}</span>
                      {p.current && <Badge className="bg-primary-soft text-primary">current</Badge>}
                      {p.status === "completed" && <Badge className="bg-success-soft text-success">completed</Badge>}
                      {p.behind && <Badge className="bg-danger-soft text-danger"><AlertTriangle className="h-3 w-3" /> behind schedule</Badge>}
                    </div>
                    <div className="mt-1 text-xs text-muted">{formatDate(p.start)} → {formatDate(p.end)} · {p.weeks} weeks · {p.topics.length} lessons · {p.remaining_hours} h remaining</div>
                    <Progress value={p.completion} className="mt-2 max-w-md" color={p.status === "completed" ? "var(--success)" : undefined} />
                  </div>
                  <ChevronDown className={cn("h-4 w-4 text-muted transition-transform", isOpen && "rotate-180")} />
                </button>
                {isOpen && (
                  <div className="grid gap-5 border-t border-border px-5 py-4 md:grid-cols-2">
                    <div className="md:col-span-2">
                      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-subtle">Lessons</h4>
                      {p.topics.length === 0 && <p className="text-sm text-muted">This phase is project and interview work — see assignments.</p>}
                      <ul className="space-y-1">
                        {p.topics.map((t) => (
                          <li key={t.slug}>
                            <Link to={`/learn/topic/${t.slug}`} className="flex items-center gap-2 rounded px-1 py-0.5 text-sm hover:bg-surface-2">
                              {t.mastery === "proficient" || t.mastery === "mastered" ? <CheckCircle2 className="h-3.5 w-3.5" style={{ color: MASTERY_META[t.mastery].color }} /> : <Circle className="h-3.5 w-3.5" style={{ color: MASTERY_META[t.mastery].color }} />}
                              <span className="flex-1 truncate">{t.title}</span>
                              {t.mastery !== "not_started" && <span className="text-sm text-muted">{MASTERY_META[t.mastery].label}</span>}
                            </Link>
                          </li>
                        ))}
                      </ul>
                    </div>
                    {p.revision.length > 0 && (
                      <div className="md:col-span-2 rounded-lg bg-warning-soft p-3">
                        <div className="mb-1 text-xs font-semibold text-warning">Revision recommended</div>
                        {p.revision.map((r) => <Link key={r.slug} to={`/learn/topic/${r.slug}`} className="mr-3 text-sm text-fg underline-offset-2 hover:underline">{r.title} ({r.best}%)</Link>)}
                      </div>
                    )}
                    <details className="group md:col-span-2">
                      <summary className="cursor-pointer text-sm font-medium text-primary">Goals, assignments and assessment</summary>
                      <div className="mt-4 grid gap-5 md:grid-cols-2">
                    <Block title="Learning objectives" items={p.objectives} />
                    <Block title="Assignments" items={p.assignments} />
                    <Block title="Mini projects" items={p.mini_projects} />
                    <div>
                      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-subtle">Assessment</h4>
                      <p className="text-sm text-muted">{p.assessment}</p>
                      {p.prerequisites.length > 0 && <p className="mt-2 text-xs text-subtle">Prerequisites: {p.prerequisites.join(", ")}</p>}
                      {p.estimated && <p className="mt-1 text-xs text-subtle">Typical effort: {p.estimated}</p>}
                    </div>
                    <Block title="Completion criteria" items={p.completion_criteria} icon={<Target className="h-3.5 w-3.5 text-primary" />} />
                      </div>
                    </details>
                  </div>
                )}
              </Card>
            </li>
          );
        })}
      </ol>
      <div className="mt-6 text-center"><Link to="/projects"><Button variant="secondary">Browse portfolio projects</Button></Link></div>
    </div>
  );
}

function Block({ title, items, icon }: { title: string; items: string[]; icon?: React.ReactNode }) {
  if (!items.length) return null;
  return (
    <div>
      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-subtle">{title}</h4>
      <ul className="space-y-1.5">
        {items.map((it, i) => <li key={i} className="flex gap-2 text-sm text-muted">{icon ?? <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-subtle" />}<span>{it}</span></li>)}
      </ul>
    </div>
  );
}
