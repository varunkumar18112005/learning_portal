import { Bookmark, CheckCircle2, StickyNote, XCircle } from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, CardBody, CardHeader, EmptyState, ErrorState, PageHeader, PageLoader, Select } from "@/components/ui";
import { useApi } from "@/hooks";
import { MASTERY_META, formatDate, relativeTime } from "@/lib/utils";

interface ProgressData {
  topics: { slug: string; title: string; module: string; chapter: string; mastery: string; score: number; time_minutes: number; completed: boolean; attempts: number; best: number }[];
  attempts: { topic: string; slug: string; score: number; date: string }[];
  activity: { date: string; minutes: number; count: number }[];
  interviews: { id: number; score: number; date: string; mode: string }[];
  submissions: { title: string; slug: string; status: string; passed: number; total: number; date: string }[];
}

export default function ProgressTracker() {
  const { data, error, loading, reload } = useApi<ProgressData>("/api/progress");
  const notes = useApi<{ topic_slug: string; title: string; updated_at: string; preview?: string }[]>("/api/notes");
  const bookmarks = useApi<{ kind: string; ref_slug: string; title: string }[]>("/api/bookmarks");
  const [mod, setMod] = useState("all");
  const modules = useMemo(() => [...new Set((data?.topics ?? []).filter((t) => t.mastery !== "not_started").map((t) => t.module))], [data]);
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load progress"} onRetry={reload} />;
  const started = data.topics.filter((t) => t.mastery !== "not_started" || t.attempts > 0 || t.time_minutes > 0);
  const topics = started.filter((t) => mod === "all" || t.module === mod);
  const hasHistory = data.attempts.length + data.submissions.length + data.interviews.length > 0;
  const totalMin = data.topics.reduce((s, t) => s + t.time_minutes, 0);

  return (
    <div>
      <PageHeader title="Progress" description={`${started.length} of ${data.topics.length} lessons started, ${Math.round(totalMin / 6) / 10} hours studied.`} />
      <Card className="mb-4">
        <CardHeader title="Study days" description="Last 26 weeks" />
        <CardBody><Heatmap activity={data.activity} /></CardBody>
      </Card>
      {hasHistory && <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title="Quiz scores" />
          <CardBody className="h-64">
            {data.attempts.length === 0 ? <EmptyState title="No assessments taken yet" /> : (
              <ResponsiveContainer>
                <LineChart data={data.attempts.map((a, i) => ({ ...a, n: i + 1 }))} margin={{ left: -20 }}>
                  <CartesianGrid stroke="var(--border)" vertical={false} />
                  <XAxis dataKey="n" tick={{ fontSize: 10, fill: "var(--fg-subtle)" }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: "var(--fg-subtle)" }} />
                  <Tooltip contentStyle={{ background: "var(--bg-elev)", border: "1px solid var(--border)", fontSize: 12 }} labelFormatter={(_, p) => p[0] ? `${p[0].payload.topic} · ${formatDate(p[0].payload.date)}` : ""} formatter={(v: number) => [`${v}%`, "Score"]} />
                  <Line dataKey="score" stroke="var(--primary)" strokeWidth={2} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Recent submissions & interviews" />
          <CardBody className="max-h-64 space-y-1 overflow-y-auto">
            {data.submissions.length === 0 && data.interviews.length === 0 && <EmptyState title="Nothing yet" />}
            {data.interviews.slice().reverse().map((s) => (
              <Link key={`i${s.id}`} to={`/interview/session/${s.id}`} className="flex items-center gap-2 rounded px-2 py-1.5 text-sm hover:bg-surface-2">
                <Badge className="bg-primary-soft text-primary">{s.score}/100</Badge><span className="flex-1 truncate">Mock interview · {s.mode.replace(/_/g, " ")}</span><span className="text-[11px] text-subtle">{relativeTime(s.date)}</span>
              </Link>
            ))}
            {data.submissions.map((s, i) => (
              <Link key={i} to={`/coding/${s.slug}`} className="flex items-center gap-2 rounded px-2 py-1.5 text-sm hover:bg-surface-2">
                {s.status === "accepted" ? <CheckCircle2 className="h-4 w-4 text-success" /> : <XCircle className="h-4 w-4 text-danger" />}
                <span className="flex-1 truncate">{s.title}</span><span className="text-xs text-muted">{s.passed}/{s.total}</span><span className="text-[11px] text-subtle">{relativeTime(s.date)}</span>
              </Link>
            ))}
          </CardBody>
        </Card>
      </div>}

      <Card className="mt-4">
        <CardHeader title="Lessons you've started" action={<Select value={mod} onChange={(e) => setMod(e.target.value)} className="w-auto"><option value="all">All modules</option>{modules.map((m) => <option key={m}>{m}</option>)}</Select>} />
        {topics.length === 0 && <p className="px-5 pb-5 pt-2 text-sm text-muted">Nothing here yet. <Link to="/learn" className="font-medium text-primary hover:underline">Open your first lesson</Link>.</p>}
        {topics.length > 0 && <div className="overflow-x-auto px-2 pb-3 pt-2">
          <table className="w-full text-sm">
            <thead><tr className="text-left text-[11px] uppercase tracking-wider text-subtle"><th className="px-3 py-2">Lesson</th><th className="px-3 py-2">Level</th><th className="px-3 py-2 text-right">Best quiz</th><th className="px-3 py-2 text-right">Time</th></tr></thead>
            <tbody>
              {topics.map((t) => {
                const m = MASTERY_META[t.mastery];
                return (
                  <tr key={t.slug} className="border-t border-border">
                    <td className="px-3 py-2"><Link to={`/learn/topic/${t.slug}`} className="hover:text-primary">{t.title}</Link><div className="text-[11px] text-subtle">{t.chapter}</div></td>
                    <td className="px-3 py-2"><Badge style={{ background: m.soft, color: m.color }}>{m.label}</Badge></td>
                    <td className="px-3 py-2 text-right tabular-nums">{t.attempts ? `${t.best}%` : "—"}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{t.time_minutes ? `${Math.round(t.time_minutes)}m` : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>}
      </Card>

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader title="Notes" />
          <CardBody className="space-y-1">
            {(notes.data ?? []).length === 0 && <EmptyState title="No notes yet" description="Open the notes panel inside any lesson." icon={<StickyNote className="h-7 w-7" />} />}
            {(notes.data ?? []).map((n) => <Link key={n.topic_slug} to={`/learn/topic/${n.topic_slug}`} className="flex justify-between rounded px-2 py-1.5 text-sm hover:bg-surface-2"><span>{n.title}</span><span className="text-[11px] text-subtle">{n.updated_at && relativeTime(n.updated_at)}</span></Link>)}
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Bookmarks" />
          <CardBody className="space-y-1">
            {(bookmarks.data ?? []).length === 0 && <EmptyState title="No bookmarks yet" icon={<Bookmark className="h-7 w-7" />} />}
            {(bookmarks.data ?? []).map((b) => <Link key={b.kind + b.ref_slug} to={b.kind === "topic" ? `/learn/topic/${b.ref_slug}` : b.kind === "project" ? `/projects/${b.ref_slug}` : `/coding/${b.ref_slug}`} className="block rounded px-2 py-1.5 text-sm hover:bg-surface-2">{b.title}</Link>)}
          </CardBody>
        </Card>
      </div>
    </div>
  );
}

function Heatmap({ activity }: { activity: { date: string; minutes: number }[] }) {
  const byDate = new Map(activity.map((a) => [a.date, a.minutes]));
  const today = new Date();
  const start = new Date(today);
  start.setDate(start.getDate() - 7 * 26 - start.getDay() + 1);
  const days: { date: string; minutes: number; future: boolean }[] = [];
  for (const d = new Date(start); d <= today || d.getDay() !== 1; d.setDate(d.getDate() + 1)) {
    const iso = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
    days.push({ date: iso, minutes: byDate.get(iso) ?? 0, future: d > today });
  }
  const weeks: (typeof days)[] = [];
  for (let i = 0; i < days.length; i += 7) weeks.push(days.slice(i, i + 7));
  const color = (m: number) => (m === 0 ? "var(--surface-2)" : m < 15 ? "color-mix(in srgb, var(--primary) 30%, transparent)" : m < 45 ? "color-mix(in srgb, var(--primary) 60%, transparent)" : "var(--primary)");
  return (
    <div className="overflow-x-auto">
      <div className="flex gap-[3px]">
        {weeks.map((w, i) => (
          <div key={i} className="flex flex-col gap-[3px]">
            {w.map((d) => <div key={d.date} title={`${d.date}: ${d.minutes} min`} className="h-3 w-3 rounded-[3px]" style={{ background: d.future ? "transparent" : color(d.minutes) }} />)}
          </div>
        ))}
      </div>
      <div className="mt-2 flex items-center gap-1 text-[10px] text-subtle">Less {[0, 10, 30, 60].map((m) => <span key={m} className="h-3 w-3 rounded-[3px]" style={{ background: color(m) }} />)} More</div>
    </div>
  );
}
