import { CheckCircle2, Circle, CircleDot, Code2, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Card, EmptyState, ErrorState, Input, PageHeader, PageLoader, Select, Stat } from "@/components/ui";
import { useTrackScope } from "@/components/TrackScope";
import { useApi } from "@/hooks";
import type { ChallengeSummary } from "@/lib/types";
import { DIFFICULTY_COLORS, cn } from "@/lib/utils";

export default function CodingLab() {
  const { query, toggle } = useTrackScope();
  const { data, error, loading, reload } = useApi<ChallengeSummary[]>(`/api/challenges${query}`);
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("all");
  const [diff, setDiff] = useState("all");
  const [status, setStatus] = useState("all");
  const categories = useMemo(() => [...new Set((data ?? []).map((c) => c.category))], [data]);
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load challenges"} onRetry={reload} />;
  const list = data.filter((c) =>
    (cat === "all" || c.category === cat) && (diff === "all" || c.difficulty === diff) && (status === "all" || c.status === status) &&
    (!q || `${c.title} ${c.tags.join(" ")}`.toLowerCase().includes(q.toLowerCase())));
  const solved = data.filter((c) => c.status === "solved").length;

  return (
    <div>
      <PageHeader eyebrow="Coding Lab" title="Practice problems" actions={toggle} description="Python runs in Pyodide and SQL in SQLite — both compiled to WebAssembly and executed in an isolated Web Worker in your browser with a hard time limit. Nothing you write runs on the server." />
      <div className="mb-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Solved" value={`${solved}/${data.length}`} icon={<CheckCircle2 className="h-4 w-4" />} accent="var(--success)" />
        {["easy", "medium", "hard"].map((d) => (
          <Stat key={d} label={d[0].toUpperCase() + d.slice(1)} value={`${data.filter((c) => c.difficulty === d && c.status === "solved").length}/${data.filter((c) => c.difficulty === d).length}`} icon={<Code2 className="h-4 w-4" />} />
        ))}
      </div>
      <Card className="mb-4 flex flex-wrap items-center gap-2 p-3">
        <div className="relative min-w-48 flex-1"><Search className="absolute left-2.5 top-2.5 h-4 w-4 text-subtle" /><Input placeholder="Search problems or tags" value={q} onChange={(e) => setQ(e.target.value)} className="pl-8" /></div>
        <Select value={cat} onChange={(e) => setCat(e.target.value)} className="w-auto"><option value="all">All categories</option>{categories.map((c) => <option key={c}>{c}</option>)}</Select>
        <Select value={diff} onChange={(e) => setDiff(e.target.value)} className="w-auto"><option value="all">Any difficulty</option><option value="easy">Easy</option><option value="medium">Medium</option><option value="hard">Hard</option></Select>
        <Select value={status} onChange={(e) => setStatus(e.target.value)} className="w-auto"><option value="all">Any status</option><option value="new">Not attempted</option><option value="attempted">Attempted</option><option value="solved">Solved</option></Select>
      </Card>
      {list.length === 0 ? <EmptyState title="No problems match" /> : (
        <Card className="divide-y divide-border">
          {list.map((c) => (
            <Link key={c.slug} to={`/coding/${c.slug}`} className="flex items-center gap-3 px-4 py-3 hover:bg-surface-2">
              {c.status === "solved" ? <CheckCircle2 className="h-4 w-4 shrink-0 text-success" /> : c.status === "attempted" ? <CircleDot className="h-4 w-4 shrink-0 text-warning" /> : <Circle className="h-4 w-4 shrink-0 text-subtle" />}
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm text-fg">{c.title}</div>
                <div className="truncate text-[11px] text-subtle">{c.category} · {c.tags.join(", ")}</div>
              </div>
              <Badge className="bg-surface-2 font-mono text-subtle normal-case">{c.language}</Badge>
              <Badge className={cn(DIFFICULTY_COLORS[c.difficulty])}>{c.difficulty}</Badge>
            </Link>
          ))}
        </Card>
      )}
    </div>
  );
}
