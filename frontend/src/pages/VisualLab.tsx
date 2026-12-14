import { ArrowLeft, BookOpen } from "lucide-react";
import { Suspense, useMemo } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Badge, Button, Card, PageHeader, Spinner } from "@/components/ui";
import { VIZ, VizById } from "@/viz/registry";

export default function VisualLab() {
  const [params, setParams] = useSearchParams();
  const active = params.get("v");
  const areas = useMemo(() => [...new Set(VIZ.map((v) => v.area))], []);
  const meta = VIZ.find((v) => v.id === active);

  if (meta) {
    return (
      <div>
        <button onClick={() => setParams({})} className="mb-3 flex items-center gap-1 text-sm text-muted hover:text-fg"><ArrowLeft className="h-4 w-4" /> All visualizations</button>
        <PageHeader eyebrow={meta.area} title={meta.title} description={meta.description}
          actions={<Link to={`/learn/topic/${meta.topic}`}><Button variant="secondary"><BookOpen className="h-4 w-4" /> Open the lesson</Button></Link>} />
        <Suspense fallback={<div className="flex h-80 items-center justify-center"><Spinner /></div>}>
          <VizById id={meta.id} />
        </Suspense>
      </div>
    );
  }

  return (
    <div>
      <PageHeader eyebrow="Visual Lab" title="Interactive visualizations" description={`${VIZ.length} simulations computed live in your browser. Every one is also embedded in the lesson that teaches it.`} />
      <div className="space-y-8">
        {areas.map((area) => (
          <section key={area}>
            <h2 className="mb-3 text-sm font-semibold text-fg">{area}</h2>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {VIZ.filter((v) => v.area === area).map((v) => (
                <button key={v.id} onClick={() => setParams({ v: v.id })} className="text-left">
                  <Card className="h-full p-4 transition-colors hover:border-primary/60">
                    <div className="font-medium text-fg">{v.title}</div>
                    <p className="mt-1 text-sm text-muted">{v.description}</p>
                    <Badge className="mt-3 bg-surface-2 text-subtle normal-case">lesson: {v.topic}</Badge>
                  </Card>
                </button>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
