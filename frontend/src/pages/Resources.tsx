import { ExternalLink, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Badge, Card, EmptyState, ErrorState, Input, PageHeader, PageLoader, Tabs } from "@/components/ui";
import { useApi } from "@/hooks";
import { cn } from "@/lib/utils";

interface Resource { slug: string; title: string; url: string; category: string; source_type: "official" | "community" | "recommended"; description: string; tags: string[] }
const SOURCE_STYLE: Record<string, string> = { official: "bg-primary-soft text-primary", community: "bg-accent-soft text-accent", recommended: "bg-success-soft text-success" };

export default function Resources() {
  const { data, error, loading, reload } = useApi<Resource[]>("/api/resources");
  const [source, setSource] = useState<"all" | "official" | "community" | "recommended">("all");
  const [cat, setCat] = useState("all");
  const [q, setQ] = useState("");
  const categories = useMemo(() => [...new Set((data ?? []).map((r) => r.category))], [data]);
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load resources"} onRetry={reload} />;
  const list = data.filter((r) => (source === "all" || r.source_type === source) && (cat === "all" || r.category === cat) &&
    (!q || `${r.title} ${r.description} ${r.tags.join(" ")}`.toLowerCase().includes(q.toLowerCase())));
  return (
    <div>
      <PageHeader eyebrow="Library" title="Resources" description="Curated links, labelled by source: official documentation from the project or vendor, community material, and our recommended books and courses." />
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Tabs value={source} onChange={setSource} items={[{ value: "all", label: "All" }, { value: "official", label: "Official docs" }, { value: "community", label: "Community" }, { value: "recommended", label: "Recommended" }]} />
        <div className="relative min-w-56 flex-1"><Search className="absolute left-2.5 top-2.5 h-4 w-4 text-subtle" /><Input className="pl-8" placeholder="Search resources" value={q} onChange={(e) => setQ(e.target.value)} /></div>
      </div>
      <div className="mb-5 flex flex-wrap gap-1.5">
        {["all", ...categories].map((c) => (
          <button key={c} onClick={() => setCat(c)} className={cn("rounded-full px-3 py-1 text-xs", cat === c ? "bg-primary text-primary-fg" : "bg-surface-2 text-muted hover:text-fg")}>{c === "all" ? "All categories" : c}</button>
        ))}
      </div>
      {list.length === 0 && <EmptyState title="No resources match" />}
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {list.map((r) => (
          <a key={r.slug} href={r.url} target="_blank" rel="noopener noreferrer">
            <Card className="group h-full p-4 transition-colors hover:border-primary/60">
              <div className="flex items-start justify-between gap-2">
                <h3 className="font-medium text-fg group-hover:text-primary">{r.title}</h3>
                <ExternalLink className="h-4 w-4 shrink-0 text-subtle" />
              </div>
              <p className="mt-1 text-sm text-muted">{r.description}</p>
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                <Badge className={SOURCE_STYLE[r.source_type]}>{r.source_type}</Badge>
                <Badge className="bg-surface-2 text-subtle normal-case">{r.category}</Badge>
                <span className="ml-auto truncate text-[10px] text-subtle">{new URL(r.url).hostname}</span>
              </div>
            </Card>
          </a>
        ))}
      </div>
    </div>
  );
}
