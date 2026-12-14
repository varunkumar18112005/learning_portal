import { Clock, History, Network, Play, Search, Timer } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Badge, Button, Card, CardBody, CardHeader, EmptyState, ErrorState, Input, Label, PageHeader, PageLoader, Select, Tabs } from "@/components/ui";
import { useApi } from "@/hooks";
import { api } from "@/lib/api";
import type { InterviewQuestion } from "@/lib/types";
import { DIFFICULTY_COLORS, cn, relativeTime } from "@/lib/utils";

interface Meta {
  categories: { key: string; title: string; count: number }[];
  modes: { key: string; title: string; categories: string[]; difficulties: string[] }[];
}
interface SessionRow { id: number; mode_title: string; status: string; overall_score: number | null; questions: number; answered: number; started_at: string }

export default function Interview() {
  const meta = useApi<Meta>("/api/interview/meta");
  const questions = useApi<InterviewQuestion[]>("/api/interview/questions");
  const sessions = useApi<SessionRow[]>("/api/interview/sessions");
  const [tab, setTab] = useState<"bank" | "design" | "simulator">("bank");
  if (meta.loading || questions.loading) return <PageLoader />;
  if (meta.error || questions.error || !meta.data || !questions.data) return <ErrorState message={meta.error ?? questions.error ?? "Failed to load"} onRetry={() => { meta.reload(); questions.reload(); }} />;

  return (
    <div>
      <PageHeader eyebrow="Interview Prep" title="Interview preparation" description={`${questions.data.length} questions with model answers and graded key points, ${questions.data.filter((q) => q.category === "system_design").length} full system-design cases, and a mock-interview simulator with feedback.`} />
      <Tabs value={tab} onChange={setTab} className="mb-5" items={[{ value: "bank", label: "Question bank" }, { value: "design", label: "System design" }, { value: "simulator", label: "Mock interview" }]} />
      {tab === "bank" && <Bank meta={meta.data} questions={questions.data.filter((q) => q.category !== "system_design")} />}
      {tab === "design" && <Design questions={questions.data.filter((q) => q.category === "system_design")} />}
      {tab === "simulator" && <Simulator meta={meta.data} sessions={sessions.data ?? []} />}
    </div>
  );
}

function Bank({ meta, questions }: { meta: Meta; questions: InterviewQuestion[] }) {
  const [cat, setCat] = useState("all");
  const [diff, setDiff] = useState("all");
  const [q, setQ] = useState("");
  const list = questions.filter((x) => (cat === "all" || x.category === cat) && (diff === "all" || x.difficulty === diff) && (!q || x.question.toLowerCase().includes(q.toLowerCase())));
  const groups = useMemo(() => {
    const g: Record<string, InterviewQuestion[]> = {};
    for (const x of list) (g[`${x.category_title} · ${x.subcategory}`] ??= []).push(x);
    return Object.entries(g);
  }, [list]);
  return (
    <div className="grid gap-5 lg:grid-cols-[220px_1fr]">
      <div className="space-y-1">
        <button onClick={() => setCat("all")} className={cn("flex w-full justify-between rounded-lg px-3 py-2 text-sm", cat === "all" ? "bg-primary-soft text-primary" : "text-muted hover:bg-surface-2")}>All <span>{questions.length}</span></button>
        {meta.categories.filter((c) => c.key !== "system_design").map((c) => (
          <button key={c.key} onClick={() => setCat(c.key)} className={cn("flex w-full justify-between rounded-lg px-3 py-2 text-left text-sm", cat === c.key ? "bg-primary-soft text-primary" : "text-muted hover:bg-surface-2")}>{c.title} <span>{c.count}</span></button>
        ))}
      </div>
      <div>
        <div className="mb-4 flex gap-2">
          <div className="relative flex-1"><Search className="absolute left-2.5 top-2.5 h-4 w-4 text-subtle" /><Input className="pl-8" placeholder="Search questions" value={q} onChange={(e) => setQ(e.target.value)} /></div>
          <Select value={diff} onChange={(e) => setDiff(e.target.value)} className="w-auto"><option value="all">Any level</option><option value="beginner">Beginner</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option></Select>
        </div>
        {groups.length === 0 && <EmptyState title="No questions match" />}
        <div className="space-y-5">
          {groups.map(([g, qs]) => (
            <div key={g}>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-subtle">{g}</h3>
              <Card className="divide-y divide-border">
                {qs.map((x) => (
                  <Link key={x.slug} to={`/interview/question/${x.slug}`} className="flex items-center gap-3 px-4 py-3 hover:bg-surface-2">
                    <span className="flex-1 text-sm text-fg">{x.question}</span>
                    <Badge className={DIFFICULTY_COLORS[x.difficulty]}>{x.difficulty}</Badge>
                  </Link>
                ))}
              </Card>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function Design({ questions }: { questions: InterviewQuestion[] }) {
  if (!questions.length) return <EmptyState title="No system design cases loaded" />;
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {questions.map((x) => (
        <Link key={x.slug} to={`/interview/question/${x.slug}`}>
          <Card className="h-full p-5 transition-colors hover:border-primary/60">
            <div className="flex items-center gap-2"><Network className="h-4 w-4 text-primary" /><Badge className={DIFFICULTY_COLORS[x.difficulty]}>{x.difficulty}</Badge></div>
            <h3 className="mt-2 font-semibold text-fg">{x.question}</h3>
            <p className="mt-1 text-xs text-muted">Clarifying questions · requirements · architecture · data & model design · scaling · deployment · monitoring · trade-offs</p>
          </Card>
        </Link>
      ))}
    </div>
  );
}

function Simulator({ meta, sessions }: { meta: Meta; sessions: SessionRow[] }) {
  const nav = useNavigate();
  const [mode, setMode] = useState(meta.modes[0].key);
  const [category, setCategory] = useState("mixed");
  const [difficulty, setDifficulty] = useState("mixed");
  const [count, setCount] = useState(5);
  const [timed, setTimed] = useState(true);
  const [secs, setSecs] = useState(240);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const m = meta.modes.find((x) => x.key === mode)!;
  async function start() {
    setBusy(true); setErr(null);
    try {
      const s = await api.post<{ id: number }>("/api/interview/sessions", { mode, category, difficulty, count, timed, seconds_per_question: secs });
      nav(`/interview/session/${s.id}`);
    } catch (e) { setErr((e as Error).message); setBusy(false); }
  }
  return (
    <div className="grid gap-5 xl:grid-cols-[1fr_340px]">
      <Card>
        <CardHeader title="Configure a mock interview" description="Questions are asked one at a time. Each answer is evaluated, then you get a weakness analysis at the end." />
        <CardBody className="space-y-5">
          <div>
            <Label>Interview mode</Label>
            <div className="grid gap-2 sm:grid-cols-2 2xl:grid-cols-3">
              {meta.modes.map((x) => (
                <button key={x.key} onClick={() => setMode(x.key)} className={cn("rounded-lg border p-3 text-left", mode === x.key ? "border-primary bg-primary-soft" : "border-border hover:border-border-strong")}>
                  <div className="text-sm font-medium text-fg">{x.title}</div>
                  <div className="mt-0.5 text-[11px] text-subtle">{x.categories.map((c) => meta.categories.find((k) => k.key === c)?.title).join(" · ")}</div>
                </button>
              ))}
            </div>
          </div>
          <div className="grid gap-4 sm:grid-cols-3">
            <div><Label>Category</Label><Select value={category} onChange={(e) => setCategory(e.target.value)}><option value="mixed">Mixed (mode default)</option>{m.categories.map((c) => <option key={c} value={c}>{meta.categories.find((k) => k.key === c)?.title}</option>)}</Select></div>
            <div><Label>Difficulty</Label><Select value={difficulty} onChange={(e) => setDifficulty(e.target.value)}><option value="mixed">Mixed ({m.difficulties.join(" / ")})</option><option value="beginner">Beginner</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option></Select></div>
            <div><Label>Questions</Label><Input type="number" min={1} max={20} value={count} onChange={(e) => setCount(Math.max(1, Math.min(20, Number(e.target.value))))} /></div>
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={timed} onChange={(e) => setTimed(e.target.checked)} className="accent-[var(--primary)]" /> <Timer className="h-4 w-4" /> Timed mode</label>
            {timed && <div className="flex items-center gap-2 text-sm"><Input type="number" min={30} max={1800} step={30} value={secs} onChange={(e) => setSecs(Number(e.target.value))} className="w-24" /> seconds per question</div>}
          </div>
          {err && <p className="text-sm text-danger">{err}</p>}
          <Button size="lg" onClick={start} loading={busy}><Play className="h-4 w-4" /> Start interview</Button>
        </CardBody>
      </Card>
      <Card>
        <CardHeader title="Past sessions" />
        <CardBody className="space-y-2">
          {sessions.length === 0 && <EmptyState title="No sessions yet" icon={<History className="h-7 w-7" />} />}
          {sessions.map((s) => (
            <Link key={s.id} to={`/interview/session/${s.id}`} className="flex items-center gap-3 rounded-lg px-2 py-2 hover:bg-surface-2">
              <div className="min-w-0 flex-1"><div className="truncate text-sm">{s.mode_title}</div><div className="flex items-center gap-1 text-[11px] text-subtle"><Clock className="h-3 w-3" />{relativeTime(s.started_at)} · {s.answered}/{s.questions} answered</div></div>
              {s.status === "finished" ? <Badge className="bg-primary-soft text-primary">{s.overall_score}/100</Badge> : <Badge className="bg-warning-soft text-warning">in progress</Badge>}
            </Link>
          ))}
        </CardBody>
      </Card>
    </div>
  );
}
