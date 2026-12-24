import { Suspense, lazy } from "react";
import { PageLoader } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";

const ClerkForm = lazy(() => import("@/components/ClerkAuth").then((m) => ({ default: m.ClerkForm })));

export default function AuthPage({ mode }: { mode: "login" | "register" }) {
  const { config } = useAuth();

  return (
    <div className="grid min-h-full lg:grid-cols-2">
      <div className="relative hidden flex-col justify-between overflow-hidden bg-hero p-12 text-white lg:flex">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-white/15">
            <svg viewBox="0 0 32 32" className="h-5 w-5">
              <path d="M8 22 L16 8 L24 22" stroke="white" strokeWidth="3" fill="none" strokeLinecap="round" strokeLinejoin="round" />
              <circle cx="16" cy="18" r="2.5" fill="white" />
            </svg>
          </div>
          <span className="font-semibold">Mastery Hub</span>
        </div>
        <div className="max-w-md">
          <h2 className="text-4xl font-semibold leading-tight tracking-tight text-balance">Learn the skills. Get the job.</h2>
          <p className="mt-4 text-lg leading-relaxed text-white/80">Short lessons, code you run in your browser, and real projects for future AI engineers and data analysts.</p>
        </div>
        <span />
      </div>
      <div className="flex items-center justify-center p-6">
        {!config ? (
          <PageLoader />
        ) : config.clerk_publishable_key ? (
          <Suspense fallback={<PageLoader />}>
            <ClerkForm publishableKey={config.clerk_publishable_key} mode={mode} />
          </Suspense>
        ) : (
          <p className="max-w-sm text-center text-sm text-muted">Sign-in is not available right now. Please refresh the page or try again later.</p>
        )}
      </div>
    </div>
  );
}
