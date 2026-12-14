import { AlertTriangle, ArrowRight, CheckCircle2, Flag, Timer } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { EvaluationView } from "@/components/EvaluationView";
import { Markdown } from "@/components/Markdown";
import { Badge, Button, Card, CardBody, CardHeader, ErrorState, PageLoader, Progress, Textarea } from "@/components/ui";
import { useApi } from "@/hooks";
import { api } from "@/lib/api";
import type { Evaluation, InterviewQuestion } from "@/lib/types";
import { cn } from "@/lib/utils";

interface SessionQ extends InterviewQuestion { response: null | { answer: string; seconds: number; evaluation: Evaluation } }
interface Session {
  id: number; mode_title: string; status: string; overall_score: number | null; time_limit_seconds: number | null; started_at: string;
  questions: SessionQ[];
  analysis?: { by_area: { area: string; score: number }[]; missing_concepts: string[] };
}

export default function MockSession() {
  const { id } = useParams();
  const { data: s, error, loading, reload, setData } = useApi<Session>(`/api/interview/sessions/${id}`);
  const [idx, setIdx] = useState<number | null>(null);
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [lastEval, setLastEval] = useState<Evaluation | null>(null);
  const [now, setNow] = useState(Date.now());
  const qStart = useRef(Date.now());

  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t); }, []);
  // Load the analysis for finished sessions (finish is idempotent).
  useEffect(() => {
    if (s && s.status === "finished" && !s.analysis) api.post<Session>(`/api/interview/sessions/${s.id}/finish`).then(setData);
  }, [s, setData]);
  useEffect(() => {
    if (s && idx === null) {
      const first = s.questions.findIndex((q) => !q.response);
      setIdx(first === -1 ? s.questions.length - 1 : first);
    }
  }, [s, idx]);

  const finish = async () => {
    if (!s) return;
    setBusy(true);
    try { setData(await api.post<Session>(`/api/interview/sessions/${s.id}/finish`)); } finally { setBusy(false); }
  };

  const remaining = s?.time_limit_seconds ? Math.max(0, Math.round(s.time_limit_seconds - (now - new Date(s.started_at).getTime()) / 1000)) : null;
  const expired = remaining === 0 && s?.status === "in_progress";
  useEffect(() => { if (expired && !busy) finish(); }, [expired]); // eslint-disable-line react-hooks/exhaustive-deps

  if (loading) return <PageLoader />;
  if (error || !s) return <ErrorState message={error ?? "Session not found"} onRetry={reload} />;
  if (s.status === "finished") return <Report s={s} />;
  if (idx === null) return <PageLoader />;
  const q = s.questions[idx];
  const answered = s.questions.filter((x) => x.response).length;

  async function submit() {
    setBusy(true);
    try {
      const seconds = Math.round((Date.now() - qStart.current) / 1000);
      const ev = await api.post<Evaluation>(`/api/interview/sessions/${s!.id}/answer`, { question_id: q.id, answer, seconds });
      setLastEval(ev);
      setData((d) => d && { ...d, questions: d.questions.map((x) => (x.id === q.id ? { ...x, response: { answer, seconds, evaluation: ev } } : x)) });
    } finally { setBusy(false); }
  }
  function next() {
    setLastEval(null); setAnswer(""); qStart.current = Date.now();
    setIdx(Math.min(s!.questions.length - 1, idx! + 1));
  }
  const isLast = idx === s.questions.length - 1;

  return (
    <div className="mx-auto max-w-3xl">
      <div className="mb-4 flex items-center gap-3">
        <div className="flex-1">
          <div className="text-xs text-muted">{s.mode_title} · question {idx + 1} of {s.questions.length}</div>
          <Progress value={(100 * answered) / s.questions.length} className="mt-1.5" />
        </div>
        {remaining !== null && (
          <div className={cn("flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-mono text-sm tabular-nums", remaining < 60 ? "bg-danger-soft text-danger" : "bg-surface-2 text-fg")}>
            <Timer className="h-4 w-4" />{Math.floor(remaining / 60)}:{String(remaining % 60).padStart(2, "0")}
          </div>
        )}
        <Button variant="secondary" size="sm" onClick={finish} loading={busy && !answer}><Flag className="h-3.5 w-3.5" /> End interview</Button>
      </div>
      <Card>
        <CardBody>
          <div className="mb-2 flex gap-1.5"><Badge className="bg-surface-2 text-subtle">{q.category_title}</Badge><Badge className="bg-surface-2 text-subtle">{q.difficulty}</Badge></div>
          <h2 className="text-lg font-semibold text-fg">{q.question}</h2>
          {q.response && !lastEval ? (
            <div className="mt-4 rounded-lg bg-surface-2 p-3 text-sm text-muted"><CheckCircle2 className="mr-1 inline h-4 w-4 text-success" /> Answered — score {q.response.evaluation.score}/10.</div>
          ) : !lastEval ? (
            <>
              <Textarea autoFocus rows={q.category === "system_design" ? 14 : 8} className="mt-4" value={answer} onChange={(e) => setAnswer(e.target.value)} placeholder="Answer as you would out loud…" />
              <div className="mt-3 flex items-center gap-2">
                <Button onClick={submit} loading={busy} disabled={answer.trim().length < 10}>Submit answer</Button>
                <span className="text-xs text-subtle">The model answer is hidden until the interview ends.</span>
              </div>
            </>
          ) : null}
          {lastEval && <div className="mt-5 border-t border-border pt-5"><EvaluationView e={lastEval} showModel={false} /></div>}
          {(lastEval || q.response) && (
            <div className="mt-4 flex justify-end">
              {isLast ? <Button onClick={finish} loading={busy}>Finish & see report</Button> : <Button onClick={next}>Next question <ArrowRight className="h-4 w-4" /></Button>}
            </div>
          )}
        </CardBody>
      </Card>
    </div>
  );
}

function Report({ s }: { s: Session }) {
  const a = s.analysis;
  return (
    <div className="mx-auto max-w-4xl space-y-5">
      <div className="text-xs text-muted"><Link to="/interview" className="hover:text-fg">Interview Prep</Link> / report</div>
      <Card>
        <CardBody className="flex flex-wrap items-center gap-6">
          <div>
            <div className="text-xs text-muted">{s.mode_title}</div>
            <div className="text-4xl font-semibold tabular-nums text-fg">{s.overall_score ?? 0}<span className="text-lg text-subtle">/100</span></div>
          </div>
          <p className="flex-1 text-sm text-muted">
            {(s.overall_score ?? 0) >= 75 ? "Strong performance. Focus on the few missing concepts below to make answers interview-ready." : (s.overall_score ?? 0) >= 50 ? "Solid base with gaps. Revisit the weakest areas below, then retake a session in the same mode." : "Several core concepts are missing. Work through the related lessons before your next mock interview."}
          </p>
        </CardBody>
      </Card>
      {a && (
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <CardHeader title="Score by area" description="Average score (0–10) per topic area" />
            <CardBody className="h-60">
              <ResponsiveContainer>
                <BarChart data={a.by_area} layout="vertical" margin={{ left: 10 }}>
                  <XAxis type="number" domain={[0, 10]} tick={{ fontSize: 10, fill: "var(--fg-subtle)" }} />
                  <YAxis type="category" dataKey="area" width={150} tick={{ fontSize: 10, fill: "var(--fg-muted)" }} />
                  <Tooltip contentStyle={{ background: "var(--bg-elev)", border: "1px solid var(--border)", fontSize: 12 }} />
                  <Bar dataKey="score" fill="var(--primary)" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </CardBody>
          </Card>
          <Card>
            <CardHeader title="Weakness analysis" description="Concepts your answers missed" />
            <CardBody>
              {a.missing_concepts.length === 0 ? <p className="text-sm text-muted">No missing concepts detected.</p> : (
                <ul className="space-y-1.5">{a.missing_concepts.map((m, i) => <li key={i} className="flex gap-2 text-sm text-muted"><AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />{m}</li>)}</ul>
              )}
            </CardBody>
          </Card>
        </div>
      )}
      {s.questions.map((q, i) => (
        <Card key={q.id}>
          <CardHeader title={`${i + 1}. ${q.question}`} description={`${q.category_title} · ${q.subcategory}`} action={q.response ? <Badge className="bg-primary-soft text-primary">{q.response.evaluation.score}/10</Badge> : <Badge className="bg-danger-soft text-danger">unanswered</Badge>} />
          <CardBody className="space-y-4">
            {q.response && <div><div className="mb-1 text-xs font-semibold uppercase tracking-wider text-subtle">Your answer</div><p className="whitespace-pre-wrap text-sm text-muted">{q.response.answer}</p></div>}
            {q.response && <EvaluationView e={q.response.evaluation} showModel={false} />}
            <details className="rounded-lg border border-border p-3"><summary className="cursor-pointer text-sm font-medium">Model answer</summary><div className="mt-2"><Markdown runnable={false}>{q.answer ?? ""}</Markdown></div></details>
            {q.related_topic && <Link to={`/learn/topic/${q.related_topic}`} className="text-xs text-primary hover:underline">Review the related lesson →</Link>}
          </CardBody>
        </Card>
      ))}
    </div>
  );
}
