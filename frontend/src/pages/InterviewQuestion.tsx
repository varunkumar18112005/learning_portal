import { BookOpen, Send } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { EvaluationView } from "@/components/EvaluationView";
import { Markdown } from "@/components/Markdown";
import { Badge, Button, Card, CardBody, CardHeader, ErrorState, PageLoader, Textarea } from "@/components/ui";
import { useApi } from "@/hooks";
import { api } from "@/lib/api";
import type { Evaluation, InterviewQuestion as Q } from "@/lib/types";
import { DIFFICULTY_COLORS } from "@/lib/utils";

const DESIGN_SECTIONS: [string, string][] = [
  ["clarifying_questions", "Clarifying questions"], ["functional_requirements", "Functional requirements"], ["non_functional_requirements", "Non-functional requirements"],
  ["architecture", "High-level architecture"], ["components", "Components"], ["data_flow", "Data flow"], ["database", "Database design"], ["model", "Model selection"],
  ["scaling", "Scaling"], ["deployment", "Deployment"], ["monitoring", "Monitoring"], ["security", "Security"], ["cost", "Cost optimisation"], ["tradeoffs", "Trade-offs"], ["follow_ups", "Follow-up questions"],
];

export default function InterviewQuestion() {
  const { slug } = useParams();
  const { data: q, error, loading, reload } = useApi<Q>(`/api/interview/questions/${slug}`);
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [ev, setEv] = useState<Evaluation | null>(null);
  const [reveal, setReveal] = useState(false);
  if (loading) return <PageLoader />;
  if (error || !q) return <ErrorState message={error ?? "Question not found"} onRetry={reload} />;
  const isDesign = q.category === "system_design";
  const details = (q.details ?? {}) as Record<string, unknown>;

  async function submit() {
    setBusy(true);
    try { setEv(await api.post<Evaluation>(`/api/interview/questions/${q!.slug}/evaluate`, { answer })); setReveal(true); } finally { setBusy(false); }
  }

  return (
    <div className="mx-auto max-w-4xl">
      <div className="mb-2 text-xs text-muted"><Link to="/interview" className="hover:text-fg">Interview Prep</Link> / {q.category_title} / {q.subcategory}</div>
      <h1 className="text-2xl font-semibold text-fg">{q.question}</h1>
      <div className="mt-2 flex flex-wrap gap-1.5">
        <Badge className={DIFFICULTY_COLORS[q.difficulty]}>{q.difficulty}</Badge>
        {q.roles.map((r) => <Badge key={r} className="bg-surface-2 text-subtle">{r.replace(/_/g, " ")}</Badge>)}
        {q.related_topic && <Link to={`/learn/topic/${q.related_topic}`}><Badge className="bg-primary-soft normal-case text-primary"><BookOpen className="h-3 w-3" /> related lesson</Badge></Link>}
      </div>

      <Card className="mt-5">
        <CardHeader title="Your answer" description={isDesign ? "Structure it: clarify → requirements → architecture → data/model → scale → deploy → monitor → trade-offs." : q.category === "behavioral" ? "Use STAR: Situation, Task, Action, Result — with numbers where possible." : "Answer as you would out loud in an interview."} />
        <CardBody>
          <Textarea rows={isDesign ? 14 : 7} value={answer} onChange={(e) => setAnswer(e.target.value)} placeholder="Type your answer…" />
          <div className="mt-3 flex gap-2">
            <Button onClick={submit} loading={busy} disabled={answer.trim().length < 20}><Send className="h-4 w-4" /> Evaluate my answer</Button>
            {!reveal && <Button variant="ghost" onClick={() => setReveal(true)}>Just show the answer</Button>}
          </div>
          {ev && <div className="mt-5 border-t border-border pt-5"><EvaluationView e={ev} showModel={false} /></div>}
        </CardBody>
      </Card>

      {reveal && (
        <div className="mt-5 space-y-4">
          <Card>
            <CardHeader title="Model answer" />
            <CardBody>
              <Markdown runnable={false}>{q.answer ?? ""}</Markdown>
              {q.key_points && q.key_points.length > 0 && (
                <div className="mt-4">
                  <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-subtle">Key points interviewers listen for</div>
                  <ul className="list-disc space-y-1 pl-5 text-sm text-muted">{q.key_points.map((k, i) => <li key={i}>{k}</li>)}</ul>
                </div>
              )}
            </CardBody>
          </Card>
          {isDesign && DESIGN_SECTIONS.filter(([k]) => details[k]).map(([k, title]) => (
            <Card key={k}>
              <CardHeader title={title} />
              <CardBody>
                {Array.isArray(details[k]) ? <ul className="list-disc space-y-1.5 pl-5 text-sm text-muted">{(details[k] as string[]).map((x, i) => <li key={i}>{x}</li>)}</ul> : <Markdown runnable={false}>{String(details[k])}</Markdown>}
              </CardBody>
            </Card>
          ))}
          {!isDesign && Array.isArray(details.follow_ups) && (
            <Card><CardHeader title="Likely follow-ups" /><CardBody><ul className="list-disc space-y-1 pl-5 text-sm text-muted">{(details.follow_ups as string[]).map((x, i) => <li key={i}>{x}</li>)}</ul></CardBody></Card>
          )}
        </div>
      )}
    </div>
  );
}
