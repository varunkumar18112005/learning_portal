import { BarChart3, Brain, Check } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";
import { cn } from "@/lib/utils";

const GOALS = [
  { role: "ai_engineer", track: "ai-engineer", title: "AI Engineer", icon: Brain, text: "Python, maths, machine learning, deep learning, generative AI and deployment." },
  { role: "data_analyst", track: "data-analyst", title: "Data Analyst", icon: BarChart3, text: "Excel, SQL, statistics, Python, charts, Power BI, Tableau and business cases." },
];

/** Picks the learner's track. Shown once to new Google users, and from "Change goal" in the menu. */
export default function Goal() {
  const { user, updateProfile } = useAuth();
  const navigate = useNavigate();
  const first = Boolean(user?.profile.needs_goal);
  const [track, setTrack] = useState(first ? "" : user?.profile.track ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function save() {
    const goal = GOALS.find((g) => g.track === track);
    if (!goal) return;
    setBusy(true);
    setError(null);
    try {
      if (first || goal.track !== user?.profile.track) await updateProfile({ target_role: goal.role });
      navigate("/", { replace: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save your goal");
      setBusy(false);
    }
  }

  return (
    <div className={cn("mx-auto w-full max-w-2xl", first ? "px-5 py-16 sm:py-24" : "py-6")}>
      <h1 className="text-3xl font-semibold tracking-tight text-fg">What do you want to become?</h1>
      <p className="mt-2 text-muted">You'll only see lessons, projects and interview questions for this goal. You can change it later without losing progress.</p>
      <div className="mt-8 grid gap-4 sm:grid-cols-2" role="radiogroup" aria-label="Learning goal">
        {GOALS.map(({ track: t, title, icon: Icon, text }) => (
          <button key={t} type="button" role="radio" aria-checked={track === t} onClick={() => setTrack(t)}
            className={cn("relative rounded-xl border-2 bg-surface p-6 text-left cursor-pointer", track === t ? "border-primary" : "border-border hover:border-border-strong")}>
            {track === t && <span className="absolute right-4 top-4 flex h-6 w-6 items-center justify-center rounded-full bg-primary text-primary-fg"><Check className="h-4 w-4" /></span>}
            <Icon className="h-7 w-7 text-primary" />
            <div className="mt-4 text-lg font-semibold text-fg">{title}</div>
            <p className="mt-1 text-sm leading-relaxed text-muted">{text}</p>
          </button>
        ))}
      </div>
      {error && <p className="mt-4 text-sm text-danger">{error}</p>}
      <Button size="lg" className="mt-8" disabled={!track} loading={busy} onClick={save}>{first ? "Start learning" : "Save goal"}</Button>
    </div>
  );
}
