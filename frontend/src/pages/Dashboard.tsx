import { AlertTriangle, ArrowRight, BookOpen, Code2, Flame, FolderKanban, Gauge, MessagesSquare, Target, Timer } from "lucide-react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Button, Card, CardBody, CardHeader, EmptyState, ErrorState, PageHeader, PageLoader, Progress, Stat } from "@/components/ui";
import { useApi } from "@/hooks";
import { MASTERY_META, cn, formatDate, relativeTime } from "@/lib/utils";

interface DashboardData {
  user: { name: string };
  overall_progress: number;
  skill_level: string;
  lessons_total: number;
  lessons_started: number;
  level_counts: { level: string; label: string; count: number }[];
  modules: { slug: string; title: string; score: number; lessons: number; proficient: number }[];
  streak: { current: number; longest: number };
  week: { day: string; date: string; minutes: number; lessons: number; quizzes: number; problems: number }[];
  weekly_hours: number;
  weekly_goal_hours: number;
  weeks: { week: string; hours: number }[];
  projects: { completed: number; total: number; in_progress: { slug: string; title: string; done: number; total: number }[] };
  coding: { solved: number; total: number };
  interview: { sessions: number; average: number | null };
  weak_areas: { slug: string | null; title: string; score: number; source: string }[];
  recommended: { slug: string; title: string; reason: string; phase: string } | null;
  roadmap: { slug: string; order: number; title: string; status: string; current: boolean; completion: number; end: string; behind: boolean }[];
  recent: { slug: string; title: string; last_visited: string }[];
}

const tooltipStyle = { background: "var(--bg-elev)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12, color: "var(--fg)" };
const SHORT: Record<string, string> = {
  "Mathematics for AI Engineers": "Math", "Programming for AI Engineers": "Python", "Data Science and Data Engineering": "Data", "Machine Learning": "ML", "Deep Learning": "DL",
  "Natural Language Processing": "NLP", "Generative AI and Large Language Models": "GenAI", "Computer Vision": "CV", "MLOps and AI Deployment": "MLOps", "Advanced AI Engineering": "Advanced",
  "Data Analytics Foundations": "Basics", "Spreadsheets: Excel and Google Sheets": "Excel", "SQL for Data Analysis": "SQL",
  "Statistics for Data Analysis": "Stats", "Python for Data Analysis": "Python", "Data Visualization and Storytelling": "Viz",
  "Business Intelligence Tools": "BI", "Business Analytics": "Business", "Data Management for Analysts": "Data mgmt", "Analyst Career Skills": "Career",
};

export default function Dashboard() {
  const { data, error, loading, reload } = useApi<DashboardData>("/api/dashboard");
  if (loading) return <PageLoader />;
  if (error || !data) return <ErrorState message={error ?? "Could not load dashboard"} onRetry={reload} />;
  const fresh = data.lessons_started === 0;
  const moduleData = data.modules.map((m) => ({ ...m, short: SHORT[m.title] ?? m.title }));
  const pie = data.level_counts.filter((l) => l.count > 0);
  const goalPct = Math.min(100, (data.weekly_hours / (data.weekly_goal_hours || 1)) * 100);

  return (
    <div>
      <PageHeader
        eyebrow={data.skill_level}
        title={`Welcome${fresh ? "" : " back"}, ${data.user.name.split(" ")[0]}`}
        description={fresh ? "Everything below fills in from your own activity: lessons you read, assessments you pass, problems you solve and projects you build." : "Here's where you stand and what to do next."}
        actions={<Link to="/roadmap"><Button variant="secondary">View roadmap</Button></Link>}
      />

      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardBody className="flex flex-col gap-5 sm:flex-row sm:items-center">
            <div className="relative h-32 w-32 shrink-0">
              <svg viewBox="0 0 100 100" className="h-full w-full -rotate-90">
                <circle cx="50" cy="50" r="42" fill="none" stroke="var(--surface-2)" strokeWidth="10" />
                <circle cx="50" cy="50" r="42" fill="none" stroke="url(#g)" strokeWidth="10" strokeLinecap="round" strokeDasharray={`${(data.overall_progress / 100) * 264} 264`} />
                <defs><linearGradient id="g"><stop offset="0" stopColor="var(--primary)" /><stop offset="1" stopColor="var(--accent)" /></linearGradient></defs>
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center">
                <span className="text-2xl font-semibold tabular-nums">{Math.round(data.overall_progress)}%</span>
                <span className="text-[10px] text-subtle">overall mastery</span>
              </div>
            </div>
            <div className="flex-1">
              {data.recommended ? (
                <>
                  <div className="text-xs font-medium uppercase tracking-wider text-primary">Recommended next</div>
                  <div className="mt-1 text-lg font-semibold text-fg">{data.recommended.title}</div>
                  <div className="text-sm text-muted">{data.recommended.reason} · {data.recommended.phase}</div>
                  <Link to={`/learn/topic/${data.recommended.slug}`}><Button className="mt-3">Start lesson <ArrowRight className="h-4 w-4" /></Button></Link>
                </>
              ) : (
                <div className="text-sm text-muted">All roadmap lessons are proficient. Head to projects and mock interviews.</div>
              )}
              <div className="mt-4 text-xs text-muted">{data.lessons_started} of {data.lessons_total} authored lessons started</div>
            </div>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="This week" description={`${data.weekly_hours.toFixed(1)} h of ${data.weekly_goal_hours} h goal`} />
          <CardBody>
            <Progress value={goalPct} color="var(--accent)" />
            <div className="mt-4 h-28">
              <ResponsiveContainer>
                <BarChart data={data.week}>
                  <XAxis dataKey="day" tick={{ fontSize: 10, fill: "var(--fg-subtle)" }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "var(--surface-2)" }} formatter={(v: number) => [`${v} min`, "Study time"]} />
                  <Bar dataKey="minutes" fill="var(--primary)" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardBody>
        </Card>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-4 lg:grid-cols-6">
        <Stat label="Daily streak" value={`${data.streak.current} d`} hint={`Longest ${data.streak.longest} d`} icon={<Flame className="h-4 w-4" />} accent="var(--warning)" />
        <Stat label="Weekly hours" value={data.weekly_hours.toFixed(1)} hint="Last 7 days" icon={<Timer className="h-4 w-4" />} />
        <Stat label="Skill level" value={data.skill_level} hint="From assessed mastery" icon={<Gauge className="h-4 w-4" />} accent="var(--accent)" />
        <Stat label="Projects done" value={`${data.projects.completed}/${data.projects.total}`} hint={`${data.projects.in_progress.length} in progress`} icon={<FolderKanban className="h-4 w-4" />} accent="var(--success)" />
        <Stat label="Problems solved" value={`${data.coding.solved}/${data.coding.total}`} hint="Coding Lab" icon={<Code2 className="h-4 w-4" />} accent="var(--chart-6)" />
        <Stat label="Mock interviews" value={data.interview.sessions} hint={data.interview.average !== null ? `Avg ${data.interview.average}/100` : "None yet"} icon={<MessagesSquare className="h-4 w-4" />} accent="var(--chart-5)" />
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader title="Topic-wise mastery" description="Average evidence score per module (reading + quizzes + coding)" />
          <CardBody className="h-72">
            {moduleData.length ? (
              <ResponsiveContainer>
                <BarChart data={moduleData} margin={{ left: -20 }}>
                  <CartesianGrid vertical={false} stroke="var(--border)" />
                  <XAxis dataKey="short" tick={{ fontSize: 11, fill: "var(--fg-muted)" }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: "var(--fg-subtle)" }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "var(--surface-2)" }} formatter={(v: number, _n, p) => [`${v} (${p.payload.proficient}/${p.payload.lessons} proficient)`, "Score"]} labelFormatter={(_l, p) => p[0]?.payload.title} />
                  <Bar dataKey="score" radius={[4, 4, 0, 0]}>{moduleData.map((_, i) => <Cell key={i} fill={`var(--chart-${(i % 6) + 1})`} />)}</Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : <EmptyState title="No lessons yet" />}
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Skills distribution" description="Mastery level across authored lessons" />
          <CardBody className="h-72">
            {fresh ? (
              <EmptyState title="Nothing measured yet" description="Open a lesson and take its assessment to start building evidence." icon={<Target className="h-8 w-8" />} />
            ) : (
              <ResponsiveContainer>
                <PieChart>
                  <Pie data={pie} dataKey="count" nameKey="label" innerRadius={55} outerRadius={85} paddingAngle={2}>
                    {pie.map((p) => <Cell key={p.level} fill={MASTERY_META[p.level].color} />)}
                  </Pie>
                  <Tooltip contentStyle={tooltipStyle} />
                </PieChart>
              </ResponsiveContainer>
            )}
          </CardBody>
          {!fresh && (
            <div className="flex flex-wrap gap-3 px-5 pb-4 text-xs text-muted">
              {pie.map((p) => <span key={p.level} className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full" style={{ background: MASTERY_META[p.level].color }} />{p.label} {p.count}</span>)}
            </div>
          )}
        </Card>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader title="Skill radar" description="Module scores at a glance" />
          <CardBody className="h-64">
            <ResponsiveContainer>
              <RadarChart data={moduleData} outerRadius="72%">
                <PolarGrid stroke="var(--border)" />
                <PolarAngleAxis dataKey="short" tick={{ fontSize: 10, fill: "var(--fg-muted)" }} />
                <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                <Radar dataKey="score" stroke="var(--primary)" fill="var(--primary)" fillOpacity={0.3} />
              </RadarChart>
            </ResponsiveContainer>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Weekly activity" description="Study hours over the last 8 weeks" />
          <CardBody className="h-64">
            <ResponsiveContainer>
              <BarChart data={data.weeks} margin={{ left: -25 }}>
                <CartesianGrid vertical={false} stroke="var(--border)" />
                <XAxis dataKey="week" tick={{ fontSize: 10, fill: "var(--fg-subtle)" }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fontSize: 10, fill: "var(--fg-subtle)" }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "var(--surface-2)" }} formatter={(v: number) => [`${v} h`, "Hours"]} />
                <Bar dataKey="hours" fill="var(--accent)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Weak areas" description="From quiz scores below 70% and interview feedback" />
          <CardBody className="space-y-2">
            {data.weak_areas.length === 0 && <EmptyState title="No weak areas detected" description="They appear here once assessments show a gap." icon={<AlertTriangle className="h-7 w-7" />} />}
            {data.weak_areas.map((w, i) => (
              <div key={i} className="flex items-center justify-between gap-3 rounded-lg bg-surface-2 px-3 py-2">
                <div className="min-w-0">
                  {w.slug ? <Link to={`/learn/topic/${w.slug}`} className="truncate text-sm text-fg hover:text-primary">{w.title}</Link> : <span className="truncate text-sm text-fg">{w.title}</span>}
                  <div className="text-[11px] text-subtle">{w.source}</div>
                </div>
                <Badge className="bg-danger-soft text-danger">{w.score}%</Badge>
              </div>
            ))}
          </CardBody>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader title="Roadmap: Beginner → Advanced AI Engineer" description="Milestones and target dates from your schedule" action={<Link to="/roadmap" className="text-xs text-primary hover:underline">Customise</Link>} />
          <CardBody>
            <ol className="space-y-2">
              {data.roadmap.map((p) => (
                <li key={p.slug} className={cn("flex items-center gap-3 rounded-lg px-3 py-2", p.current && "bg-primary-soft")}>
                  <span className={cn("flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold", p.status === "completed" ? "bg-success text-white" : p.current ? "bg-primary text-primary-fg" : "bg-surface-2 text-muted")}>{p.order}</span>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm text-fg">{p.title.replace(/^Phase \d+: /, "")}</div>
                    <Progress value={p.completion} className="mt-1" color={p.status === "completed" ? "var(--success)" : undefined} />
                  </div>
                  <div className="w-24 text-right text-[11px] text-subtle">
                    {p.behind ? <span className="text-danger">behind · </span> : null}{formatDate(p.end)}
                  </div>
                </li>
              ))}
            </ol>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Recently studied" />
          <CardBody className="space-y-1">
            {data.recent.length === 0 && <EmptyState title="No lessons opened yet" action={<Link to="/learn"><Button size="sm"><BookOpen className="h-4 w-4" /> Browse curriculum</Button></Link>} />}
            {data.recent.map((r) => (
              <Link key={r.slug} to={`/learn/topic/${r.slug}`} className="flex items-center justify-between rounded-lg px-2 py-2 text-sm hover:bg-surface-2">
                <span className="truncate text-fg">{r.title}</span>
                <span className="shrink-0 text-[11px] text-subtle">{relativeTime(r.last_visited)}</span>
              </Link>
            ))}
            {data.projects.in_progress.length > 0 && <div className="pt-3 text-xs font-medium text-muted">Projects in progress</div>}
            {data.projects.in_progress.map((p) => (
              <Link key={p.slug} to={`/projects/${p.slug}`} className="block rounded-lg px-2 py-2 hover:bg-surface-2">
                <div className="flex justify-between text-sm"><span className="truncate text-fg">{p.title}</span><span className="text-xs text-subtle">{p.done}/{p.total}</span></div>
                <Progress value={(100 * p.done) / p.total} className="mt-1" color="var(--success)" />
              </Link>
            ))}
          </CardBody>
        </Card>
      </div>
    </div>
  );
}
