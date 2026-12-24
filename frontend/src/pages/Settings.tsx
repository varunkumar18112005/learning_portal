import { TRACK_TITLES } from "@/lib/roles";
import { Link } from "react-router-dom";
import { useState } from "react";
import { Button, Card, CardBody, CardHeader, Input, Label, PageHeader, Select } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";

export default function Settings() {
  const { user, updateProfile } = useAuth();
  const { theme, toggle } = useTheme();
  const p = user!.profile;
  const [form, setForm] = useState({ name: user!.name, schedule_months: p.schedule_months, weekly_goal_hours: p.weekly_goal_hours, start_date: p.start_date });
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
            <div><Label>Goal</Label><div className="flex h-9 items-center gap-3 text-sm text-fg">{TRACK_TITLES[p.track]}<Link to="/goal" className="font-medium text-primary hover:underline">Change</Link></div></div>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Study plan" description="Sets the dates on your roadmap." />
          <CardBody className="grid gap-4 sm:grid-cols-3">
            <div><Label htmlFor="months">Plan length</Label><Select id="months" value={form.schedule_months} onChange={set("schedule_months")}>{[3, 6, 9, 12].map((m) => <option key={m} value={m}>{m} months</option>)}</Select></div>
            <div><Label htmlFor="hours">Hours per week</Label><Input id="hours" type="number" min={1} max={80} value={form.weekly_goal_hours} onChange={set("weekly_goal_hours")} /></div>
            <div><Label htmlFor="start">Start date</Label><Input id="start" type="date" value={form.start_date} onChange={set("start_date")} /></div>
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Appearance" />
          <CardBody className="space-y-3 text-sm">
            <div className="flex items-center justify-between"><span>Theme</span><Button type="button" variant="secondary" size="sm" onClick={toggle}>{theme === "dark" ? "Switch to light" : "Switch to dark"}</Button></div>
          </CardBody>
        </Card>
        {err && <p className="text-sm text-danger">{err}</p>}
        <div className="flex items-center gap-3"><Button type="submit" loading={busy}>Save changes</Button>{saved && <span className="text-sm text-success">Saved</span>}</div>
      </form>
    </div>
  );
}
