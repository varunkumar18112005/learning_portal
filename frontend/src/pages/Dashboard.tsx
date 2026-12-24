import { ArrowRight, Check } from "lucide-react";
import { Link } from "react-router-dom";
import { Button, ErrorState, PageLoader, Progress } from "@/components/ui";
import { useApi } from "@/hooks";
import { cn } from "@/lib/utils";

interface DashboardData {
  user: { name: string };
  track: { title: string };
  lessons_total: number;
  lessons_started: number;
  streak: { current: number };
  weekly_hours: number;
  weekly_goal_hours: number;
  weak_areas: { slug: string | null; title: string; score: number }[];
  recommended: { slug: string; title: string; reason: string; phase: string } | null;
  roadmap: { slug: string; order: number; title: string; status: string; current: boolean; completion: number }[];
  recent: { slug: string; title: string }[];
}

const phaseName = (t: string) => t.replace(/^Phase \d+: /, "");

function LessonLinks({ title, items }: { title: string; items: { slug: string; title: string; note?: string }[] }) {
  return (
    <section>
      <h2 className="text-lg font-semibold text-fg">{title}</h2>
      <ul className="mt-3 divide-y divide-border border-y border-border">
        {items.map((r) => (
          <li key={r.slug}>
            <Link to={`/learn/topic/${r.slug}`} className="flex items-center justify-between gap-4 py-3 text-[15px] text-fg hover:text-primary">
              <span className="min-w-0">{r.title}</span>
              {r.note ? <span className="shrink-0 text-sm text-muted">{r.note}</span> : <ArrowRight className="h-4 w-4 shrink-0 text-subtle" />}
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}

export default function Dashboard() {
  const { data, error, loading, reload } = useApi<DashboardData>("/api/dashboard");
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load your home page"} onRetry={reload} />;

  const next = data.recommended;
  const at = Math.max(0, data.roadmap.findIndex((p) => p.current));
  const phases = data.roadmap.slice(at, at + 4);
  const review = data.weak_areas.filter((w) => w.slug).slice(0, 3).map((w) => ({ slug: w.slug!, title: w.title, note: `${w.score}% on quiz` }));
  const recent = data.recent.filter((r) => r.slug !== next?.slug).slice(0, 3);

  return (
    <div className="mx-auto max-w-4xl">
      <h1 className="text-3xl font-semibold tracking-tight text-fg">Hi, {data.user.name.split(" ")[0]}</h1>

      <section className="mt-6 rounded-2xl bg-hero p-6 text-white sm:p-9">
        {next ? (
          <>
            <p className="text-sm text-white/75">{next.reason.startsWith("Next") ? "Your next lesson" : next.reason}</p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-balance sm:text-3xl">{next.title}</h2>
            <p className="mt-2 text-white/75">{phaseName(next.phase)}</p>
            <Link to={`/learn/topic/${next.slug}`} className="btn-anim mt-7 inline-flex h-11 items-center gap-2 rounded-lg bg-white px-5 font-medium text-hero">
              {next.reason.startsWith("Next") ? "Start lesson" : "Continue"} <ArrowRight className="h-4 w-4" />
            </Link>
          </>
        ) : (
          <>
            <h2 className="text-2xl font-semibold tracking-tight">You've finished every lesson</h2>
            <p className="mt-2 text-white/75">Build a project or practise a mock interview next.</p>
            <Link to="/projects" className="btn-anim mt-7 inline-flex h-11 items-center gap-2 rounded-lg bg-white px-5 font-medium text-hero">See projects <ArrowRight className="h-4 w-4" /></Link>
          </>
        )}
      </section>

      <p className="mt-5 flex flex-wrap gap-x-8 gap-y-2 text-[15px] text-muted">
        <span><b className="font-semibold text-fg tabular-nums">{data.lessons_started}</b> of {data.lessons_total} lessons started</span>
        <span><b className="font-semibold text-fg tabular-nums">{data.weekly_hours.toFixed(1)}</b> of {data.weekly_goal_hours} hours this week</span>
        <span><b className="font-semibold text-fg tabular-nums">{data.streak.current}</b>-day streak</span>
      </p>

      <section className="mt-12">
        <div className="flex items-baseline justify-between gap-4">
          <h2 className="text-lg font-semibold text-fg">Your {data.track.title} path</h2>
          <Link to="/roadmap" className="text-sm font-medium text-primary hover:underline">See all {data.roadmap.length} phases</Link>
        </div>
        <ol className="mt-3 divide-y divide-border border-y border-border">
          {phases.map((p) => (
            <li key={p.slug} className="flex items-center gap-4 py-4">
              <span className={cn("flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-sm font-semibold tabular-nums", p.current ? "bg-primary text-primary-fg" : "bg-surface-2 text-muted")}>
                {p.status === "completed" ? <Check className="h-4 w-4" /> : p.order}
              </span>
              <span className={cn("min-w-0 flex-1 text-[15px]", p.current ? "font-medium text-fg" : "text-muted")}>{phaseName(p.title)}</span>
              {p.current && <span className="flex w-28 shrink-0 items-center gap-2 text-sm text-muted tabular-nums sm:w-44"><Progress value={p.completion} />{Math.round(p.completion)}%</span>}
            </li>
          ))}
        </ol>
      </section>

      {(review.length > 0 || recent.length > 0) && (
        <div className="mt-12 grid gap-10 md:grid-cols-2">
          {review.length > 0 && <LessonLinks title="Review these" items={review} />}
          {recent.length > 0 && <LessonLinks title="Recently opened" items={recent} />}
        </div>
      )}
      {data.lessons_total === 0 && <Link to="/learn"><Button className="mt-8">Browse lessons</Button></Link>}
    </div>
  );
}
