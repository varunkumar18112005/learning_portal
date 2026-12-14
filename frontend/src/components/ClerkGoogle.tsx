/**
 * "Continue with Google" through Clerk.
 *
 * Clerk runs the Google OAuth flow. When it finishes, the Clerk session token is exchanged
 * at POST /api/auth/clerk for the app's own session cookie, and the Clerk session is closed —
 * everything else in the app keeps using its normal login. This module is lazy-loaded, so
 * Clerk's code is only downloaded on the sign-in pages.
 */
import { ClerkProvider, HandleSSOCallback, useAuth as useClerkAuth, useClerk, useSignIn } from "@clerk/react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "@/context/AuthContext";

const CALLBACK_PATH = "/sso-callback";
const COMPLETE_PATH = "/auth/google-complete";

function Provider({ publishableKey, children }: { publishableKey: string; children: ReactNode }) {
  return (
    <ClerkProvider publishableKey={publishableKey} signInUrl="/login" signUpUrl="/register" afterSignOutUrl="/login">
      {children}
    </ClerkProvider>
  );
}

function GoogleLogo() {
  return (
    <svg viewBox="0 0 48 48" className="h-5 w-5" aria-hidden="true">
      <path fill="#FFC107" d="M43.6 20.5H42V20H24v8h11.3C33.7 32.7 29.2 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 12.9 4 4 12.9 4 24s8.9 20 20 20 20-8.9 20-20c0-1.3-.1-2.4-.4-3.5z" />
      <path fill="#FF3D00" d="M6.3 14.7l6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 16.3 4 9.7 8.3 6.3 14.7z" />
      <path fill="#4CAF50" d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.1 26.7 36 24 36c-5.2 0-9.6-3.3-11.3-8l-6.5 5C9.5 39.6 16.2 44 24 44z" />
      <path fill="#1976D2" d="M43.6 20.5H42V20H24v8h11.3c-.8 2.2-2.2 4.2-4.1 5.6l6.2 5.2C37 39.2 44 34 44 24c0-1.3-.1-2.4-.4-3.5z" />
    </svg>
  );
}

function GoogleButtonInner() {
  const { signIn } = useSignIn();
  const { isLoaded, isSignedIn } = useClerkAuth();
  const navigate = useNavigate();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const start = async () => {
    setError(null);
    if (isSignedIn) {                 // a Clerk session already exists: just exchange it
      navigate(COMPLETE_PATH);
      return;
    }
    setBusy(true);
    const origin = window.location.origin;
    const { error: err } = await signIn.sso({
      strategy: "oauth_google",
      redirectCallbackUrl: origin + CALLBACK_PATH,
      redirectUrl: origin + COMPLETE_PATH,
    });
    if (err) {
      setBusy(false);
      setError(err.message || "Could not start Google sign-in");
    }
  };

  return (
    <>
      <button
        type="button"
        onClick={start}
        disabled={!isLoaded || busy}
        className="btn-anim flex h-11 w-full items-center justify-center gap-3 rounded-lg border border-border bg-surface px-4 text-sm font-medium text-fg shadow-sm hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-60"
      >
        <GoogleLogo />
        {busy ? "Redirecting to Google…" : "Continue with Google"}
      </button>
      {error && <p className="mt-2 text-center text-xs text-danger">{error}</p>}
    </>
  );
}

export function GoogleSignInButton({ publishableKey }: { publishableKey: string }) {
  return (
    <div className="mt-4">
      <div className="mb-4 flex items-center gap-3 text-xs text-subtle">
        <div className="h-px flex-1 bg-border" />
        or
        <div className="h-px flex-1 bg-border" />
      </div>
      <Provider publishableKey={publishableKey}>
        <GoogleButtonInner />
      </Provider>
    </div>
  );
}

function CenteredMessage({ children }: { children: ReactNode }) {
  return <div className="flex min-h-screen items-center justify-center p-6 text-center text-sm text-muted">{children}</div>;
}

/** Route `/sso-callback`: Clerk finishes the Google OAuth redirect here. */
export function SsoCallbackPage({ publishableKey }: { publishableKey: string }) {
  const navigate = useNavigate();
  return (
    <Provider publishableKey={publishableKey}>
      <CenteredMessage>Finishing Google sign-in…</CenteredMessage>
      <HandleSSOCallback
        navigateToApp={() => navigate(COMPLETE_PATH, { replace: true })}
        navigateToSignIn={() => navigate("/login?google=failed", { replace: true })}
        navigateToSignUp={() => navigate("/login?google=failed", { replace: true })}
      />
    </Provider>
  );
}

function CompleteInner() {
  const { isLoaded, isSignedIn, getToken } = useClerkAuth();
  const clerk = useClerk();
  const { clerkLogin } = useAuth();
  const navigate = useNavigate();
  const [error, setError] = useState<string | null>(null);
  const started = useRef(false);

  useEffect(() => {
    if (!isLoaded || started.current) return;
    started.current = true;
    if (!isSignedIn) {
      navigate("/login?google=failed", { replace: true });
      return;
    }
    (async () => {
      try {
        const token = await getToken();
        if (!token) throw new Error("No Clerk session token");
        await clerkLogin(token);
        await clerk.signOut().catch(() => undefined);   // the app's own cookie is the session from here on
        navigate("/", { replace: true });
      } catch (e) {
        await clerk.signOut().catch(() => undefined);
        setError(e instanceof Error ? e.message : "Google sign-in failed");
      }
    })();
  }, [isLoaded, isSignedIn, getToken, clerk, clerkLogin, navigate]);

  return (
    <CenteredMessage>
      {error ? (
        <span>
          <span className="block text-danger">{error}</span>
          <a className="mt-2 inline-block text-primary hover:underline" href="/login">
            Back to sign in
          </a>
        </span>
      ) : (
        "Signing you in…"
      )}
    </CenteredMessage>
  );
}

/** Route `/auth/google-complete`: exchange the Clerk session for the app's session. */
export function GoogleCompletePage({ publishableKey }: { publishableKey: string }) {
  return (
    <Provider publishableKey={publishableKey}>
      <CompleteInner />
    </Provider>
  );
}
