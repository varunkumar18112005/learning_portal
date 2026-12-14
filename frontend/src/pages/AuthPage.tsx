import { Brain, Code2, LineChart, MessagesSquare } from "lucide-react";
import { Suspense, lazy, useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

const ClerkGoogleButton = lazy(() => import("@/components/ClerkGoogle").then((m) => ({ default: m.GoogleSignInButton })));
import { Button, Input, Label } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";

declare global {
  interface Window {
    google?: {
      accounts: {
        id: {
          initialize: (o: { client_id: string; callback: (r: { credential: string }) => void }) => void;
          renderButton: (el: HTMLElement, o: Record<string, unknown>) => void;
        };
      };
    };
  }
}

function GoogleButton() {
  const { config, googleLogin } = useAuth();
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (!config?.google_client_id || !ref.current) return;
    const clientId = config.google_client_id;
    const init = () => {
      window.google?.accounts.id.initialize({
        client_id: clientId,
        callback: async ({ credential }) => {
          try {
            await googleLogin(credential);
            navigate("/");
          } catch (e) {
            setError(e instanceof Error ? e.message : "Google sign-in failed");
          }
        },
      });
      if (ref.current) window.google?.accounts.id.renderButton(ref.current, { theme: "filled_black", size: "large", width: 320, text: "continue_with" });
    };
    if (window.google) init();
    else {
      const s = document.createElement("script");
      s.src = "https://accounts.google.com/gsi/client";
      s.async = true;
      s.onload = init;
      document.head.appendChild(s);
    }
  }, [config, googleLogin, navigate]);

  if (!config?.google_client_id) return null;
  return (
    <div className="mt-4">
      <div className="mb-4 flex items-center gap-3 text-xs text-subtle">
        <div className="h-px flex-1 bg-border" />
        or
        <div className="h-px flex-1 bg-border" />
      </div>
      <div ref={ref} className="flex justify-center" />
      {error && <p className="mt-2 text-center text-xs text-danger">{error}</p>}
    </div>
  );
}

export default function AuthPage({ mode }: { mode: "login" | "register" }) {
  const { login, register, config } = useAuth();
  const [params] = useSearchParams();
  const googleFailed = params.get("google") === "failed";
  const [name, setName] = useState("");
  const [goal, setGoal] = useState("ai_engineer");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (mode === "register" && password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    setBusy(true);
    try {
      if (mode === "login") await login(email, password);
      else await register(name, email, password, goal);
      navigate("/");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid min-h-full lg:grid-cols-2">
      <div className="relative hidden flex-col justify-between overflow-hidden border-r border-border bg-bg-elev p-12 lg:flex">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-primary to-accent">
            <svg viewBox="0 0 32 32" className="h-5 w-5">
              <path d="M8 22 L16 8 L24 22" stroke="white" strokeWidth="3" fill="none" strokeLinecap="round" strokeLinejoin="round" />
              <circle cx="16" cy="18" r="2.5" fill="white" />
            </svg>
          </div>
          <span className="font-semibold">AI Engineer Mastery Hub</span>
        </div>
        <div className="max-w-md">
          <h2 className="text-3xl font-semibold leading-tight tracking-tight">From zero to industry-ready AI engineer or data analyst.</h2>
          <p className="mt-3 text-muted">Two complete career tracks: in-depth lessons, code you run yourself, real projects with milestones, and interview practice graded against what interviewers listen for.</p>
          <ul className="mt-8 space-y-4 text-sm">
            {[
              [Brain, "Deep lessons with derivations, code, and interactive simulations"],
              [LineChart, "Mastery measured by assessments — not by page views"],
              [MessagesSquare, "Mock interviews for AI and data-analyst roles, with feedback"],
              [Code2, "Run real Python and SQL right in your browser"],
            ].map(([Icon, text], i) => {
              const I = Icon as typeof Brain;
              return (
                <li key={i} className="flex items-start gap-3">
                  <I className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
                  <span className="text-muted">{text as string}</span>
                </li>
              );
            })}
          </ul>
        </div>
        <p className="text-xs text-subtle">AI Engineer: Python · Math · ML · DL · NLP · GenAI · CV · MLOps<br />Data Analyst: Excel · SQL · Statistics · pandas · Visualisation · Power BI · Tableau</p>
      </div>
      <div className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm">
          <h1 className="text-2xl font-semibold tracking-tight">{mode === "login" ? "Welcome back" : "Create your account"}</h1>
          <p className="mt-1 text-sm text-muted">{mode === "login" ? "Sign in to continue your learning path." : "Your progress is saved to your account across sessions."}</p>
          <form onSubmit={submit} className="mt-8 space-y-4">
            {mode === "register" && (
              <div>
                <Label htmlFor="name">Name</Label>
                <Input id="name" value={name} onChange={(e) => setName(e.target.value)} required autoComplete="name" />
              </div>
            )}
            {mode === "register" && (
              <div>
                <Label>I want to become</Label>
                <div className="grid grid-cols-2 gap-2">
                  {[["ai_engineer", "AI Engineer", "ML, deep learning, GenAI, MLOps"], ["data_analyst", "Data Analyst", "SQL, Excel, stats, BI, dashboards"]].map(([v, t, d]) => (
                    <button type="button" key={v} onClick={() => setGoal(v)}
                      className={`rounded-lg border p-3 text-left transition-all ${goal === v ? "border-primary bg-primary-soft shadow-sm" : "border-border hover:border-border-strong"}`}>
                      <div className="text-sm font-medium text-fg">{t}</div>
                      <div className="mt-0.5 text-[11px] text-muted">{d}</div>
                    </button>
                  ))}
                </div>
                <p className="mt-1 text-[11px] text-subtle">You can switch tracks any time in Settings.</p>
              </div>
            )}
            <div>
              <Label htmlFor="email">Email</Label>
              <Input id="email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" />
            </div>
            <div>
              <Label htmlFor="password">Password</Label>
              <Input id="password" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={mode === "register" ? 8 : undefined} autoComplete={mode === "login" ? "current-password" : "new-password"} />
              {mode === "register" && <p className="mt-1 text-[11px] text-subtle">At least 8 characters. Stored as a bcrypt hash.</p>}
            </div>
            {error && <p className="rounded-lg bg-danger-soft px-3 py-2 text-sm text-danger">{error}</p>}
            <Button type="submit" className="w-full" size="lg" loading={busy}>
              {mode === "login" ? "Sign in" : "Create account"}
            </Button>
          </form>
          {config?.clerk_publishable_key ? (
            <Suspense fallback={<div className="mt-4 h-[76px]" />}>
              <ClerkGoogleButton publishableKey={config.clerk_publishable_key} />
            </Suspense>
          ) : (
            <GoogleButton />
          )}
          {googleFailed && <p className="mt-3 text-center text-xs text-danger">Google sign-in didn't complete. Please try again.</p>}
          <p className="mt-6 text-center text-sm text-muted">
            {mode === "login" ? (
              <>
                New here?{" "}
                <Link className="text-primary hover:underline" to="/register">
                  Create an account
                </Link>
              </>
            ) : (
              <>
                Already have an account?{" "}
                <Link className="text-primary hover:underline" to="/login">
                  Sign in
                </Link>
              </>
            )}
          </p>
        </div>
      </div>
    </div>
  );
}
