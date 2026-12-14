import { BarChart3, Brain, Briefcase, Code2, Database, Eye, FileSpreadsheet, LayoutDashboard, Network, PieChart, Rocket, Server, Sigma, Sparkles, Table2, Type } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { useAuth } from "@/context/AuthContext";
import { TRACK_TITLES } from "@/lib/roles";
import { cn } from "@/lib/utils";
import { Card, ErrorState, PageHeader, PageLoader, Progress } from "@/components/ui";
import { useApi } from "@/hooks";
import type { ModuleSummary } from "@/lib/types";

export const MODULE_ICONS: Record<string, typeof Brain> = {
  sigma: Sigma, code: Code2, database: Database, brain: Brain, network: Network, text: Type, sparkles: Sparkles, eye: Eye, server: Server, rocket: Rocket,
  spreadsheet: FileSpreadsheet, table: Table2, chart: BarChart3, pie: PieChart, dashboard: LayoutDashboard, briefcase: Briefcase,
};

export default function Learning() {
  const { user } = useAuth();
  const [params, setParams] = useSearchParams();
  const myTrack = user?.profile.track ?? "ai-engineer";
  const track = params.get("track") ?? myTrack;
  const { data, error, loading, reload } = useApi<ModuleSummary[]>(`/api/modules?track=${track}`);
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load curriculum"} onRetry={reload} />;
  const totalLessons = data.reduce((s, m) => s + m.lesson_count, 0);
  return (
    <div>
      <div className="mb-5 inline-flex rounded-xl border border-border bg-surface p-1">
        {Object.entries(TRACK_TITLES).map(([key, title]) => (
          <button key={key} onClick={() => setParams(key === myTrack ? {} : { track: key })}
            className={cn("rounded-lg px-4 py-1.5 text-sm font-medium transition-all", key === track ? "bg-primary text-primary-fg shadow-sm" : "text-muted hover:text-fg")}>
            {title} track{key === myTrack ? " · yours" : ""}
          </button>
        ))}
      </div>
      <PageHeader
        title={`${TRACK_TITLES[track] ?? "Learning"} learning path`}
        description={`${data.length} modules · ${totalLessons} lessons. Start with module 1 or jump to any topic. Every lesson has clear explanations, worked examples, runnable code and a short quiz.`}
        actions={<Link to="/roadmap" className="text-sm text-primary hover:underline">Follow the roadmap →</Link>}
      />
      <div className="stagger grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {data.map((m) => {
          const Icon = MODULE_ICONS[m.icon] ?? Brain;
          return (
            <Link key={m.slug} to={`/learn/module/${m.slug}`}>
              <Card className="group h-full p-6 transition-shadow hover:shadow-md">
                <div className="flex items-start gap-3">
                  <div className="rounded-lg bg-primary-soft p-2 text-primary"><Icon className="h-5 w-5" /></div>
                  <div className="min-w-0 flex-1">
                    <div className="text-[11px] font-medium text-subtle">Module {m.order}</div>
                    <h3 className="font-semibold text-fg group-hover:text-primary">{m.title}</h3>
                  </div>
                </div>
                <p className="mt-3 line-clamp-3 text-sm text-muted">{m.description}</p>
                <div className="mt-4 flex items-center justify-between text-xs text-muted">
                  <span>{m.lesson_count ? `${m.lesson_count} lessons` : "Lessons coming soon"}</span>
                  <span className="tabular-nums">{Math.round(m.progress)}%</span>
                </div>
                <Progress value={m.progress} className="mt-1.5" />
              </Card>
            </Link>
          );
        })}
      </div>
    </div>
  );
}
