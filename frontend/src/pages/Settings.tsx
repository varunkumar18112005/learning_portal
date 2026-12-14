import { ROLES } from "@/lib/roles";
import { useState } from "react";
import { Button, Card, CardBody, CardHeader, Input, Label, PageHeader, Select } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";

export default function Settings() {
  const { user, updateProfile, config } = useAuth();
  const { theme, toggle } = useTheme();
  const p = user!.profile;
  const [form, setForm] = useState({ name: user!.name, target_role: p.target_role, skill_level: p.skill_level, preferred_difficulty: p.preferred_difficulty, schedule_months: p.schedule_months, weekly_goal_hours: p.weekly_goal_hours, start_date: p.start_date });
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const set = (k: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => { setSaved(false); setForm({ ...form, [k]: e.target.type === "number" ? Number(e.target.value) : e.target.value }); };

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true); setErr(null);
    try { await updateProfile(form); setSaved(true); } catch (x) { setErr((x as Error).message); } finally { setBusy(false); }
  }

  return (
    <div className="mx-auto max-w-2xl">
      <PageHeader title="Settings" />
      <form onSubmit={save} className="space-y-4">
        <Card>
          <CardHeader title="Profile" description={user!.email} />
          <CardBody className="grid gap-4 sm:grid-cols-2">
            <div><Label htmlFor="name">Name</Label><Input id="name" value={form.name} onChange={set("name")} required /></div>
            <div><Label htmlFor="role">Target role</Label>
              <Select id="role" value={form.target_role} onChange={set("target_role")}>
                {ROLES.map((r) => <option key={r.value} value={r.value}>{r.label}</option>)}
              </Select></div>
            <div><Label htmlFor="lvl">Current level</Label>
              <Select id="lvl" value={form.skill_level} onChange={set("skill_level")}><option value="beginner">Beginner</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option><option value="research">Research</option></Select></div>
            <div><Label htmlFor="diff">Default lesson difficulty</Label>
              <Select id="diff" value={form.preferred_difficulty} onChange={set("preferred_difficulty")}><option value="beginner">Beginner</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option><option value="research">Research</option></Select></div>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Learning schedule" description="Drives the roadmap's phase dates and pace warnings." />
          <CardBody className="grid gap-4 sm:grid-cols-3">
            <div><Label htmlFor="months">Plan length</Label><Select id="months" value={form.schedule_months} onChange={set("schedule_months")}>{[3, 6, 9, 12].map((m) => <option key={m} value={m}>{m} months</option>)}</Select></div>
            <div><Label htmlFor="hours">Hours per week</Label><Input id="hours" type="number" min={1} max={80} value={form.weekly_goal_hours} onChange={set("weekly_goal_hours")} /></div>
            <div><Label htmlFor="start">Start date</Label><Input id="start" type="date" value={form.start_date} onChange={set("start_date")} /></div>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Appearance & sign-in" />
          <CardBody className="space-y-3 text-sm">
            <div className="flex items-center justify-between"><span>Theme</span><Button type="button" variant="secondary" size="sm" onClick={toggle}>{theme === "dark" ? "Switch to light" : "Switch to dark"}</Button></div>
            <div className="flex items-center justify-between"><span>Google sign-in</span><span className={config?.google_client_id ? "text-success" : "text-subtle"}>{config?.google_client_id ? "Enabled" : "Not configured (GOOGLE_CLIENT_ID)"}</span></div>
          </CardBody>
        </Card>
        {err && <p className="text-sm text-danger">{err}</p>}
        <div className="flex items-center gap-3"><Button type="submit" loading={busy}>Save changes</Button>{saved && <span className="text-sm text-success">Saved</span>}</div>
      </form>
    </div>
  );
}
