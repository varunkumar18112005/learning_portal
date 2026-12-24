import { BarChart3, Brain, Briefcase, ChevronRight, Code2, Database, Eye, FileSpreadsheet, LayoutDashboard, Network, PieChart, Rocket, Server, Sigma, Sparkles, Table2, Type } from "lucide-react";
import { Link } from "react-router-dom";
import { ErrorState, PageHeader, PageLoader, Progress } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";
import { useApi } from "@/hooks";
import { TRACK_TITLES } from "@/lib/roles";
import type { ModuleSummary } from "@/lib/types";

const MODULE_ICONS: Record<string, typeof Brain> = {
  sigma: Sigma, code: Code2, database: Database, brain: Brain, network: Network, text: Type, sparkles: Sparkles, eye: Eye, server: Server, rocket: Rocket,
  spreadsheet: FileSpreadsheet, table: Table2, chart: BarChart3, pie: PieChart, dashboard: LayoutDashboard, briefcase: Briefcase,
};

export default function Learning() {
  const { user } = useAuth();
  const { data, error, loading, reload } = useApi<ModuleSummary[]>("/api/modules");
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load lessons"} onRetry={reload} />;
  const modules = data.filter((m) => m.lesson_count > 0);
  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader title="Lessons" description={`${modules.length} modules for ${TRACK_TITLES[user?.profile.track ?? "ai-engineer"]}s. Home shows what to study next, or open any module here.`} />
      <ol className="stagger divide-y divide-border overflow-hidden rounded-xl border border-border bg-surface">
        {modules.map((m) => {
          const Icon = MODULE_ICONS[m.icon] ?? Brain;
          return (
            <li key={m.slug}>
              <Link to={`/learn/module/${m.slug}`} className="group flex items-center gap-4 px-5 py-5 hover:bg-surface-2 sm:gap-5">
                <Icon className="h-6 w-6 shrink-0 text-primary" />
                <div className="min-w-0 flex-1">
                  <h2 className="font-semibold text-fg group-hover:text-primary">{m.title}</h2>
                  <p className="mt-0.5 line-clamp-1 text-sm text-muted">{m.description}</p>
                </div>
                <div className="hidden w-32 shrink-0 sm:block">
                  <div className="mb-1.5 flex justify-between text-sm text-muted tabular-nums"><span>{m.lesson_count} lessons</span><span>{Math.round(m.progress)}%</span></div>
                  <Progress value={m.progress} />
                </div>
                <ChevronRight className="h-5 w-5 shrink-0 text-subtle" />
              </Link>
            </li>
          );
        })}
      </ol>
      <p className="mt-6 text-sm text-muted">Want to read more? See the <Link to="/resources" className="font-medium text-primary hover:underline">recommended books and docs</Link>.</p>
    </div>
  );
}
