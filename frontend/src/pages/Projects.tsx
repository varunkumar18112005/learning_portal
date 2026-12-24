import { Clock, FolderKanban } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Card, EmptyState, ErrorState, PageHeader, PageLoader, Progress, Tabs } from "@/components/ui";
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
  const { data, error, loading, reload } = useApi<ProjectSummary[]>("/api/projects");
  const [tier, setTier] = useState<(typeof TIERS)[number]["value"]>("all");
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load projects"} onRetry={reload} />;
  const list = data.filter((p) => tier === "all" || p.tier === tier);
  return (
    <div>
      <PageHeader title="Projects" description="Build something real for your portfolio, one milestone at a time." />
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <Tabs value={tier} onChange={setTier} items={TIERS.filter((t) => t.value === "all" || data.some((p) => p.tier === t.value)).map((t) => ({ ...t }))} />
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
                <div className="flex-1"><p className="mt-1 line-clamp-2 text-sm text-muted">{p.summary}</p></div>
                <p className="mt-3 text-sm text-muted">{p.stack.slice(0, 3).map((s) => s.replace(/\s*\([^)]*$/, "")).join(", ")}</p>
                {p.milestones_done > 0 && <div className="mt-4 flex items-center gap-3 text-sm text-muted tabular-nums"><Progress value={pct} />{p.milestones_done}/{p.milestones_total}</div>}
              </Card>
            </Link>
          );
        })}
      </div>
    </div>
  );
}
