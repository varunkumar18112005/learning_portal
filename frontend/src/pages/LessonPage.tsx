import { AnimatePresence, motion } from "framer-motion";
import { ArrowLeft, ArrowRight, Bookmark, BookmarkCheck, CheckCircle2, ChevronDown, Clock, NotebookPen, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, Navigate, useParams } from "react-router-dom";
import { Markdown } from "@/components/Markdown";
import { Quiz } from "@/components/Quiz";
import { Badge, Button, ErrorState, PageLoader, Textarea } from "@/components/ui";
import { useApi } from "@/hooks";
import { api } from "@/lib/api";
import type { TopicDetail } from "@/lib/types";
import { MASTERY_META, cn } from "@/lib/utils";

/** Lesson sections render in the order they appear in the lesson file. */
type Part = { key: string; title: string };

/** Shown open. Everything else is optional depth, folded until the learner opens it. */
const ESSENTIAL = new Set(["overview", "intuition", "simple", "easy", "example", "simulation", "python", "summary", "assessment"]);
const FULL_KEY = "lesson-show-full";
const TITLES: Record<string, string> = {
  why: "Why this matters", technical: "How it works, in detail", python_full: "Full program (longer, optional)",
  assessment: "Quick quiz",
};


function Reveal({ label, children }: { label: string; children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-3">
      <button onClick={() => setOpen(!open)} className="flex items-center gap-1 text-sm font-medium text-primary hover:underline cursor-pointer">
        <ChevronDown className={cn("h-4 w-4 transition-transform", open && "rotate-180")} /> {open ? "Hide" : label}
      </button>
      {open && <div className="mt-3 rounded-lg bg-surface-2 p-4">{children}</div>}
    </div>
  );
}

function NotesPanel({ slug }: { slug: string }) {
  const [content, setContent] = useState<string | null>(null);
  const [status, setStatus] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const timer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => {
    api.get<{ content: string }>(`/api/notes/${slug}`).then((n) => setContent(n.content)).catch(() => setContent(""));
  }, [slug]);
  const save = (v: string) => {
    setContent(v);
    setStatus("saving");
    clearTimeout(timer.current);
    timer.current = setTimeout(() => api.put(`/api/notes/${slug}`, { content: v }).then(() => setStatus("saved")).catch(() => setStatus("error")), 700);
  };
  if (content === null) return null;
  return (
    <div>
      <Textarea rows={16} value={content} onChange={(e) => save(e.target.value)} placeholder="Write your own notes for this lesson. They are saved automatically." />
      <div className="mt-1 text-right text-[11px] text-subtle">{status === "saving" ? "Saving…" : status === "saved" ? "Saved" : status === "error" ? "Could not save" : ""}</div>
    </div>
  );
}

export default function LessonPage() {
  const { slug = "" } = useParams();
  const { data, error, loading, reload, setData } = useApi<TopicDetail>(`/api/topics/${slug}`);
  const [notesOpen, setNotesOpen] = useState(false);
  const [bookmarked, setBookmarked] = useState(false);
  const [active, setActive] = useState<string>("");
  const sentSections = useRef(new Set<string>());
  const [full, setFull] = useState(() => localStorage.getItem(FULL_KEY) === "1");
  const [opened, setOpened] = useState<Set<string>>(new Set());
  // The simple starter program replaces the longer worked example as the thing to read first.
  const hasSimple = !!data?.lesson?.sections.some((s) => s.key === "simple");
  const isEssential = (key: string) => ESSENTIAL.has(key) && !(key === "example" && hasSimple);
  const isOpen = (key: string) => full || isEssential(key) || opened.has(key);
  const toggleFull = () => { localStorage.setItem(FULL_KEY, full ? "0" : "1"); setFull(!full); setOpened(new Set()); };

  useEffect(() => {
    sentSections.current = new Set(data?.progress.sections_read ?? []);
    setOpened(new Set());
  }, [slug, data?.slug]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    api.get<{ kind: string; ref_slug: string }[]>("/api/bookmarks").then((b) => setBookmarked(b.some((x) => x.kind === "topic" && x.ref_slug === slug))).catch(() => {});
  }, [slug]);

  const lesson = data?.lesson;
  const parts: Part[] = useMemo(() => {
    if (!lesson) return [];
    const out: Part[] = lesson.sections.filter((s) => s.key !== "next" && s.key !== "assessment").map((s) => ({ key: s.key, title: s.key === "why" ? TITLES.why : s.key === "python_full" ? TITLES.python_full : s.key === "technical" && /^(how it works|detailed technical)/i.test(s.title) ? TITLES.technical : s.title }));
    if (lesson.practice.length && !out.some((p) => p.key === "practice")) out.push({ key: "practice", title: "Practice problems" });
    if (lesson.interview.length && !out.some((p) => p.key === "interview")) out.push({ key: "interview", title: "Interview questions" });
    if (lesson.has_quiz) out.push({ key: "assessment", title: TITLES.assessment });
    return out;
  }, [lesson]);
  const sectionMap = useMemo(() => Object.fromEntries((lesson?.sections ?? []).map((s) => [s.key, s])), [lesson]);
  // Visualisations listed in the lesson's front-matter but not embedded inline are shown after the intuition.
  const extraViz = useMemo(() => {
    if (!lesson) return { key: "", ids: [] as string[] };
    const all = lesson.sections.map((s) => s.body).join("\n");
    const ids = lesson.visualizations.filter((id) => !all.includes(`::viz[${id}]`));
    const key = ["intuition", "easy", "overview"].find((k) => lesson.sections.some((s) => s.key === k)) ?? lesson.sections[0]?.key ?? "";
    return { key, ids };
  }, [lesson]);

  // Time-on-lesson heartbeat (only while the tab is visible).
  useEffect(() => {
    if (!data?.has_lesson) return;
    const id = setInterval(() => {
      if (document.visibilityState === "visible") api.post(`/api/topics/${slug}/progress`, { seconds: 30 }).catch(() => {});
    }, 30_000);
    return () => clearInterval(id);
  }, [slug, data?.has_lesson]);

  const markRead = useCallback((key: string) => {
    if (sentSections.current.has(key)) return;
    sentSections.current.add(key);
    api.post<{ sections_read: string[]; mastery: string; score: number }>(`/api/topics/${slug}/progress`, { section: key })
      .then((r) => setData((d) => (d ? { ...d, progress: { ...d.progress, sections_read: r.sections_read }, mastery: r.mastery as TopicDetail["mastery"], score: r.score } : d)))
      .catch(() => {});
  }, [slug, setData]);
  const openPart = (key: string) => { setOpened((o) => new Set(o).add(key)); markRead(key); };
  const closePart = (key: string) => setOpened((o) => { const n = new Set(o); n.delete(key); return n; });

  // Mark open sections read as they scroll into view.
  const observe = useCallback((node: HTMLElement | null) => {
    if (!node) return;
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        const key = (e.target as HTMLElement).dataset.key!;
        setActive(key);
        if ((e.target as HTMLElement).dataset.open === "1") markRead(key);   // a folded section has not been read
      }
    }, { rootMargin: "-15% 0px -70% 0px" });
    node.querySelectorAll("section[data-key]").forEach((s) => io.observe(s));
  }, [markRead]);

  if (loading) return <PageLoader />;
  if (error) return <ErrorState message={error} onRetry={reload} />;
  if (!data) return null;
  if (data.redirect) return <Navigate to={`/learn/topic/${data.redirect}`} replace />;

  const toggleBookmark = async () => {
    const r = await api.post<{ bookmarked: boolean }>("/api/bookmarks", { kind: "topic", ref_slug: slug, title: data.title });
    setBookmarked(r.bookmarked);
  };
  const markComplete = async () => {
    const r = await api.post<{ completed: boolean; mastery: string; score: number }>(`/api/topics/${slug}/progress`, { completed: !data.progress.completed });
    setData((d) => (d ? { ...d, progress: { ...d.progress, completed: r.completed }, mastery: r.mastery as TopicDetail["mastery"], score: r.score } : d));
  };
  const mastery = MASTERY_META[data.mastery];
  const next = lesson?.next ?? data.following;

  const prevNext = (
    <div className="mt-12 grid gap-3 border-t border-border pt-6 sm:grid-cols-2">
      {data.prev ? (
        <Link to={`/learn/topic/${data.prev.slug}`} className="group rounded-xl border border-border bg-surface p-4 hover:border-primary">
          <div className="flex items-center gap-1 text-xs text-muted"><ArrowLeft className="h-3.5 w-3.5" /> Previous</div>
          <div className="mt-1 font-medium text-fg group-hover:text-primary">{data.prev.title}</div>
        </Link>
      ) : <span />}
      {next && (
        <Link to={`/learn/topic/${next.slug}`} className="group rounded-xl border border-border bg-surface p-4 text-right hover:border-primary">
          <div className="flex items-center justify-end gap-1 text-xs text-muted">Next <ArrowRight className="h-3.5 w-3.5" /></div>
          <div className="mt-1 font-medium text-fg group-hover:text-primary">{next.title}</div>
        </Link>
      )}
    </div>
  );

  const breadcrumb = (
    <div className="mb-3 flex flex-wrap items-center gap-1.5 text-sm text-muted">
      <Link to="/learn" className="hover:text-fg">Lessons</Link><span className="text-subtle">/</span>
      <Link to={`/learn/module/${data.module.slug}`} className="hover:text-fg">{data.module.title}</Link>
    </div>
  );

  if (!lesson) {
    return (
      <div className="mx-auto max-w-3xl">
        {breadcrumb}
        <h1 className="text-3xl font-semibold tracking-tight text-fg">{data.title}</h1>
        <div className="mt-6 rounded-xl border border-border bg-surface p-6">
          <h2 className="font-semibold text-fg">This lesson is being written</h2>
          <p className="mt-2 text-muted">It will appear in the {data.module.title} module once it is complete. Meanwhile, continue with the lessons that are ready.</p>
        </div>
        {prevNext}
      </div>
    );
  }

  const renderBody = (key: string) => {
    if (key === "interview") {
      return (
        <div className="space-y-3">
          {sectionMap.interview && <Markdown>{sectionMap.interview.body}</Markdown>}
          {lesson.interview.map((q, i) => (
            <div key={i} className="rounded-xl border border-border bg-surface p-5">
              <div className="font-medium text-fg">{q.q}</div>
              <Reveal label="Show answer"><Markdown runnable={false}>{q.a}</Markdown></Reveal>
            </div>
          ))}
        </div>
      );
    }
    if (key === "practice") {
      return (
        <div className="space-y-3">
          {sectionMap.practice && <Markdown>{sectionMap.practice.body}</Markdown>}
          {lesson.practice.map((q, i) => (
            <div key={i} className="rounded-xl border border-border bg-surface p-5">
              <div className="flex gap-3 text-fg"><span className="font-semibold text-subtle">{i + 1}.</span><div className="flex-1"><Markdown runnable={false}>{q.q}</Markdown></div></div>
              <Reveal label="Show solution"><Markdown>{q.solution.includes("\n") && /def |import |print\(/.test(q.solution) && !q.solution.includes("```") ? q.solution.replace(/(def [\s\S]*)$/m, "```python\n$1\n```") : q.solution}</Markdown></Reveal>
            </div>
          ))}
        </div>
      );
    }
    if (key === "assessment") {
      return (
        <div>
          <p className="mb-4 text-muted">Score 70% or more to pass this lesson.</p>
          <Quiz slug={slug} onResult={(r) => setData((d) => (d ? { ...d, mastery: r.mastery, score: r.mastery_score } : d))} />
        </div>
      );
    }
    const body = sectionMap[key].body;
    if (key === extraViz.key && extraViz.ids.length) {
      return <Markdown>{`${body}\n\n${extraViz.ids.map((id) => `::viz[${id}]`).join("\n\n")}\n`}</Markdown>;
    }
    return <Markdown>{body}</Markdown>;
  };

  return (
    <div className="grid gap-10 xl:grid-cols-[minmax(0,1fr)_240px]">
      <article className="mx-auto w-full min-w-0 max-w-3xl">
        {breadcrumb}
        <h1 className="text-3xl font-semibold tracking-tight text-fg sm:text-4xl">{data.title}</h1>
        <p className="mt-3 text-lg leading-relaxed text-muted">{lesson.summary}</p>
        <div className="mt-4 flex flex-wrap items-center gap-2 text-xs">
          <Badge className="bg-surface-2 normal-case text-muted"><Clock className="h-3 w-3" />{data.minutes} min</Badge>
          {data.mastery !== "not_started" && <Badge style={{ background: mastery.soft, color: mastery.color }}>{mastery.label}</Badge>}
          <div className="ml-auto flex items-center gap-1">
            <Button variant="ghost" size="sm" onClick={toggleBookmark} aria-label="Bookmark">{bookmarked ? <BookmarkCheck className="h-4 w-4 text-primary" /> : <Bookmark className="h-4 w-4" />}</Button>
            <Button variant="ghost" size="sm" onClick={() => setNotesOpen(!notesOpen)}><NotebookPen className="h-4 w-4" /> Notes</Button>
          </div>
        </div>
        {lesson.prerequisites.length > 0 && (
          <div className="mt-4 text-sm text-muted">
            <span className="font-medium text-fg">Know first: </span>
            {lesson.prerequisites.map((p, i) => (
              <span key={p.slug}>{i > 0 && ", "}{p.has_lesson ? <Link to={`/learn/topic/${p.slug}`} className="text-primary hover:underline">{p.title}</Link> : p.title}</span>
            ))}
          </div>
        )}

        <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-y border-border py-3 text-sm text-muted">
          <span>{full ? "Showing the full lesson." : "Showing the essentials. Open a folded section for more detail."}</span>
          <button onClick={toggleFull} className="font-medium text-primary hover:underline cursor-pointer">{full ? "Show essentials only" : "Show full lesson"}</button>
        </div>

        <div ref={observe} className="mt-10">
          {parts.map((p, i) => {
            const shown = isOpen(p.key);
            const optional = !isEssential(p.key) && !full;
            const afterFold = i > 0 && !isOpen(parts[i - 1].key);
            return (
              <section key={p.key} id={`s-${p.key}`} data-key={p.key} data-open={shown ? "1" : "0"} className={cn("scroll-mt-24", i > 0 && (shown ? "mt-12" : afterFold ? "mt-2" : "mt-10"))}>
                {optional ? (
                  <button onClick={() => (shown ? closePart(p.key) : openPart(p.key))} aria-expanded={shown}
                    className="flex w-full items-center justify-between gap-3 rounded-lg bg-surface-2 px-4 py-3 text-left text-[15px] font-medium text-fg hover:text-primary cursor-pointer">
                    <h2>{p.title}</h2>
                    <ChevronDown className={cn("h-4 w-4 shrink-0 text-muted transition-transform", shown && "rotate-180")} />
                  </button>
                ) : (
                  <h2 className="mb-4 text-2xl font-semibold tracking-tight text-fg">{p.title}</h2>
                )}
                {shown && <div className={optional ? "pt-5" : undefined}>{renderBody(p.key)}</div>}
              </section>
            );
          })}
        </div>

        <div className="mt-12 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-surface p-5">
          <div>
            <div className="font-medium text-fg">{data.progress.completed ? "You finished this lesson" : "Finished reading?"}</div>
            <div className="text-sm text-muted">Mark it complete, then pass the quiz to finish the topic.</div>
          </div>
          <Button variant={data.progress.completed ? "success" : "primary"} onClick={markComplete}>
            <CheckCircle2 className="h-4 w-4" /> {data.progress.completed ? "Completed" : "Mark as complete"}
          </Button>
        </div>
        {prevNext}
      </article>

      <nav className="hidden xl:block" aria-label="On this page">
        <div className="sticky top-24">
          <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-subtle">On this page</div>
          <div className="space-y-0.5 border-l border-border">
            {parts.filter((p) => isOpen(p.key)).map((p) => (
              <a key={p.key} href={`#s-${p.key}`} className={cn("-ml-px block border-l-2 py-1.5 pl-3 text-sm", active === p.key ? "border-primary font-medium text-fg" : "border-transparent text-muted hover:text-fg")}>
                {p.title}
              </a>
            ))}
          </div>
        </div>
      </nav>

      <AnimatePresence>
        {notesOpen && (
          <motion.aside
            initial={{ x: 480, opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            exit={{ x: 480, opacity: 0 }}
            transition={{ type: "tween", duration: 0.2 }}
            className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-border bg-bg-elev p-5 shadow-2xl"
          >
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold text-fg"><NotebookPen className="h-4 w-4 text-primary" /> My notes</div>
              <button onClick={() => setNotesOpen(false)} className="rounded-md p-1 text-muted hover:text-fg cursor-pointer" aria-label="Close notes"><X className="h-4 w-4" /></button>
            </div>
            <NotesPanel slug={slug} />
          </motion.aside>
        )}
      </AnimatePresence>
    </div>
  );
}
