import { CheckCircle2, Circle, Copy, Github } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Markdown } from "@/components/Markdown";
import { Badge, Button, Card, CardBody, CardHeader, ErrorState, PageHeader, PageLoader, Progress, Textarea } from "@/components/ui";
import { useApi } from "@/hooks";
import { api } from "@/lib/api";
import type { Milestone } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ProjectData {
  slug: string; title: string; tier: string; summary: string; data: Record<string, unknown>; milestones: Milestone[];
}

/** The 18 sections of every project guide, in reading order. */
const SECTIONS: { key: string; title: string }[] = [
  { key: "problem", title: "Problem statement" },
  { key: "use_case", title: "Real-world use case" },
  { key: "skills", title: "Required skills" },
  { key: "stack", title: "Tech stack" },
  { key: "dataset", title: "Dataset" },
  { key: "architecture", title: "Architecture" },
  { key: "folder_structure", title: "Folder structure" },
  { key: "roadmap", title: "Implementation roadmap" },
  { key: "steps", title: "Step-by-step implementation" },
  { key: "code", title: "Key code" },
  { key: "testing", title: "Testing strategy" },
  { key: "metrics", title: "Evaluation metrics" },
  { key: "deployment", title: "Deployment guide" },
  { key: "improvements", title: "Possible improvements" },
  { key: "readme", title: "README template" },
  { key: "resume", title: "Resume bullet points" },
  { key: "interview", title: "Interview questions about this project" },
  { key: "showcase", title: "GitHub showcase tips" },
];

export default function ProjectDetail() {
  const { slug } = useParams();
  const { data, error, loading, reload, setData } = useApi<ProjectData>(`/api/projects/${slug}`);
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Project not found"} onRetry={reload} />;
  const done = data.milestones.filter((m) => m.completed).length;
  const present = SECTIONS.filter((s) => data.data[s.key] !== undefined && data.data[s.key] !== null && data.data[s.key] !== "");

  function updateMilestone(key: string, patch: Partial<Milestone>) {
    setData((d) => d && { ...d, milestones: d.milestones.map((m) => (m.key === key ? { ...m, ...patch } : m)) });
  }

  return (
    <div>
      <div className="mb-2 text-xs text-muted"><Link to="/projects" className="hover:text-fg">Projects</Link> / {data.tier}</div>
      <PageHeader eyebrow={`${data.tier} project${data.data.duration ? ` · ${data.data.duration}` : ""}`} title={data.title} description={data.summary} />
      <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
        <div className="min-w-0 space-y-4">
          <Card className="p-3">
            <div className="flex flex-wrap gap-1.5">{present.map((s, i) => <a key={s.key} href={`#p-${s.key}`} className="rounded-md bg-surface-2 px-2 py-1 text-[11px] text-muted hover:text-fg">{i + 1}. {s.title}</a>)}</div>
          </Card>
          {present.map((s, i) => (
            <Card key={s.key} id={`p-${s.key}`} className="scroll-mt-20">
              <CardHeader title={`${i + 1}. ${s.title}`} />
              <CardBody><SectionValue k={s.key} value={data.data[s.key]} /></CardBody>
            </Card>
          ))}
        </div>
        <aside className="space-y-4 lg:sticky lg:top-20 lg:self-start">
          <Card>
            <CardHeader title="Milestones" description={`${done}/${data.milestones.length} complete — tick each one when its checkpoints pass`} />
            <CardBody className="space-y-3">
              <Progress value={data.milestones.length ? (100 * done) / data.milestones.length : 0} color="var(--success)" />
              {data.milestones.map((m) => <MilestoneRow key={m.key} slug={data.slug} m={m} onChange={(p) => updateMilestone(m.key, p)} />)}
            </CardBody>
          </Card>
        </aside>
      </div>
    </div>
  );
}

function MilestoneRow({ slug, m, onChange }: { slug: string; m: Milestone; onChange: (p: Partial<Milestone>) => void }) {
  const [open, setOpen] = useState(false);
  const [notes, setNotes] = useState(m.notes);
  const [busy, setBusy] = useState(false);
  async function save(completed: boolean) {
    setBusy(true);
    try {
      await api.post(`/api/projects/${slug}/milestones/${m.key}`, { completed, notes });
      onChange({ completed, notes, completed_at: completed ? new Date().toISOString() : null });
    } finally { setBusy(false); }
  }
  return (
    <div className={cn("rounded-lg border p-3", m.completed ? "border-success/40 bg-success-soft/40" : "border-border")}>
      <button className="flex w-full items-start gap-2 text-left" onClick={() => setOpen(!open)}>
        {m.completed ? <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-success" /> : <Circle className="mt-0.5 h-4 w-4 shrink-0 text-subtle" />}
        <span className="text-sm font-medium text-fg">{m.title}</span>
      </button>
      {open && (
        <div className="mt-2 space-y-2 pl-6">
          <p className="text-xs text-muted">{m.description}</p>
          {m.checkpoints.length > 0 && (
            <ul className="space-y-1">{m.checkpoints.map((c, i) => <li key={i} className="text-xs text-muted">☐ {c}</li>)}</ul>
          )}
          <Textarea rows={2} placeholder="Notes, links to your repo or results…" value={notes} onChange={(e) => setNotes(e.target.value)} className="text-xs" />
          <div className="flex gap-2">
            {m.completed ? (
              <>
                <Button size="sm" variant="secondary" loading={busy} onClick={() => save(true)}>Save notes</Button>
                <Button size="sm" variant="ghost" loading={busy} onClick={() => save(false)}>Mark incomplete</Button>
              </>
            ) : <Button size="sm" variant="success" loading={busy} onClick={() => save(true)}>Mark milestone complete</Button>}
          </div>
        </div>
      )}
    </div>
  );
}

function CopyBlock({ text, lang = "" }: { text: string; lang?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="relative">
      <button onClick={() => { navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1500); }} className="absolute right-2 top-2 flex items-center gap-1 rounded bg-surface-2 px-2 py-1 text-[11px] text-muted hover:text-fg">
        <Copy className="h-3 w-3" />{copied ? "Copied" : "Copy"}
      </button>
      <pre className={cn("overflow-x-auto rounded-lg bg-code p-4 text-xs leading-relaxed text-fg", lang && `language-${lang}`)}><code>{text}</code></pre>
    </div>
  );
}

function SectionValue({ k, value }: { k: string; value: unknown }) {
  if (k === "folder_structure" && typeof value === "string") return <CopyBlock text={value} />;
  if (k === "readme" && typeof value === "string") return <CopyBlock text={value} lang="markdown" />;
  if (k === "stack" && Array.isArray(value)) return <div className="flex flex-wrap gap-2">{value.map((s) => <Badge key={String(s)} className="bg-surface-2 text-fg normal-case">{String(s)}</Badge>)}</div>;
  if (k === "resume" && Array.isArray(value)) return <ul className="space-y-2">{value.map((r, i) => <li key={i} className="flex gap-2 text-sm"><span className="text-primary">▸</span><span className="flex-1">{String(r)}</span><button onClick={() => navigator.clipboard.writeText(String(r))} className="text-subtle hover:text-fg" aria-label="Copy"><Copy className="h-3.5 w-3.5" /></button></li>)}</ul>;
  if (k === "showcase" && Array.isArray(value)) return <ul className="space-y-1.5">{value.map((r, i) => <li key={i} className="flex gap-2 text-sm text-muted"><Github className="mt-0.5 h-3.5 w-3.5 shrink-0" />{String(r)}</li>)}</ul>;
  if (typeof value === "string") return <Markdown>{value}</Markdown>;
  if (Array.isArray(value)) {
    if (value.every((v) => typeof v === "string")) return <ul className="list-disc space-y-1.5 pl-5 text-sm text-muted marker:text-subtle">{value.map((v, i) => <li key={i}><Markdown runnable={false} className="prose-inline">{v as string}</Markdown></li>)}</ul>;
    return (
      <div className="space-y-4">
        {value.map((v, i) => {
          const o = v as Record<string, string>;
          if (o.q) return <QA key={i} q={o.q} a={o.a} />;
          return (
            <div key={i} className="flex gap-3">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-primary-soft text-xs font-semibold text-primary">{i + 1}</span>
              <div className="min-w-0 flex-1">
                <div className="font-medium text-fg">{o.title ?? o.name}</div>
                {(o.body ?? o.description) && <Markdown>{o.body ?? o.description}</Markdown>}
              </div>
            </div>
          );
        })}
      </div>
    );
  }
  if (value && typeof value === "object") {
    return <dl className="space-y-2">{Object.entries(value as Record<string, unknown>).map(([kk, vv]) => <div key={kk}><dt className="text-xs font-semibold uppercase tracking-wider text-subtle">{kk.replace(/_/g, " ")}</dt><dd className="text-sm text-muted">{typeof vv === "string" ? <Markdown>{vv}</Markdown> : JSON.stringify(vv)}</dd></div>)}</dl>;
  }
  return null;
}

function QA({ q, a }: { q: string; a?: string }) {
  const [show, setShow] = useState(false);
  return (
    <div className="rounded-lg border border-border p-3">
      <div className="text-sm font-medium text-fg">{q}</div>
      {a && (show ? <div className="mt-2"><Markdown>{a}</Markdown></div> : <button onClick={() => setShow(true)} className="mt-1 text-xs text-primary hover:underline">Show model answer</button>)}
    </div>
  );
}
