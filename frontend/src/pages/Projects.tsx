import { Clock, FolderKanban } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Card, EmptyState, ErrorState, PageHeader, PageLoader, Progress, Tabs } from "@/components/ui";
import { useTrackScope } from "@/components/TrackScope";
import { useApi } from "@/hooks";
import type { ProjectSummary } from "@/lib/types";
import { cn } from "@/lib/utils";

const TIERS = [
  { value: "all", label: "All" },
  { value: "beginner", label: "Beginner" },
  { value: "intermediate", label: "Intermediate" },
  { value: "advanced", label: "Advanced" },
  { value: "industry", label: "Industry" },
  { value: "research", label: "Research" },
] as const;
const TIER_STYLE: Record<string, string> = {
  beginner: "bg-success-soft text-success", intermediate: "bg-warning-soft text-warning", advanced: "bg-danger-soft text-danger",
  industry: "bg-primary-soft text-primary", research: "bg-accent-soft text-accent",
};

export default function Projects() {
  const { query, toggle } = useTrackScope();
  const { data, error, loading, reload } = useApi<ProjectSummary[]>(`/api/projects${query}`);
  const [tier, setTier] = useState<(typeof TIERS)[number]["value"]>("all");
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load projects"} onRetry={reload} />;
  const list = data.filter((p) => tier === "all" || p.tier === tier);
  return (
    <div>
      <PageHeader eyebrow="Portfolio" title="Projects" description="Complete build guides — problem, dataset, architecture, step-by-step implementation, tests, deployment, README and resume bullets — with milestones you tick off as you build." />
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <Tabs value={tier} onChange={setTier} items={TIERS.map((t) => ({ ...t }))} />
        {toggle}
      </div>
      {list.length === 0 && <EmptyState title="No projects in this tier" icon={<FolderKanban className="h-8 w-8" />} />}
      <div className="stagger grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {list.map((p) => {
          const pct = p.milestones_total ? (100 * p.milestones_done) / p.milestones_total : 0;
          return (
            <Link key={p.slug} to={`/projects/${p.slug}`}>
              <Card className="flex h-full flex-col p-5 transition-colors hover:border-primary/60">
                <div className="flex items-center justify-between gap-2">
                  <Badge className={cn(TIER_STYLE[p.tier])}>{p.tier}</Badge>
                  {p.duration && <span className="flex items-center gap-1 text-[11px] text-subtle"><Clock className="h-3 w-3" />{p.duration}</span>}
                </div>
                <h3 className="mt-3 font-semibold text-fg">{p.title}</h3>
                <p className="mt-1 line-clamp-3 flex-1 text-sm text-muted">{p.summary}</p>
                <div className="mt-3 flex flex-wrap gap-1">{p.stack.slice(0, 6).map((s) => <span key={s} className="rounded bg-surface-2 px-1.5 py-0.5 text-[10px] text-subtle">{s}</span>)}</div>
                <div className="mt-4 flex justify-between text-xs text-muted"><span>Milestones</span><span>{p.milestones_done}/{p.milestones_total}</span></div>
                <Progress value={pct} className="mt-1" color="var(--success)" />
              </Card>
            </Link>
          );
        })}
      </div>
    </div>
  );
}
