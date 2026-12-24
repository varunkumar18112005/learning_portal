/**
 * Sign-in and sign-up through Clerk (the only way into the app).
 *
 * Clerk shows its own forms with the methods enabled in the Clerk Dashboard. When it finishes,
 * the Clerk session token is exchanged at POST /api/auth/clerk for the app's session cookie and
 * the Clerk session is closed. This module is lazy-loaded, so Clerk's code is only downloaded
 * on the sign-in pages.
 */
import { ClerkProvider, SignIn, SignUp, useAuth as useClerkAuth, useClerk } from "@clerk/react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "@/context/AuthContext";

const COMPLETE_PATH = "/auth/complete";

const appearance = {
  variables: {
    colorPrimary: "var(--primary)",
    colorPrimaryForeground: "var(--primary-fg)",
    colorBackground: "var(--surface)",
    colorForeground: "var(--fg)",
    colorMutedForeground: "var(--fg-muted)",
    colorInput: "var(--surface)",
    colorInputForeground: "var(--fg)",
    colorNeutral: "var(--fg)",
    colorDanger: "var(--danger)",
    fontFamily: "inherit",
  },
};

function Provider({ publishableKey, children }: { publishableKey: string; children: ReactNode }) {
  return (
    <ClerkProvider publishableKey={publishableKey} signInUrl="/login" signUpUrl="/register" afterSignOutUrl="/login" appearance={appearance}>
      {children}
    </ClerkProvider>
  );
}

export function ClerkForm({ publishableKey, mode }: { publishableKey: string; mode: "login" | "register" }) {
  return (
    <Provider publishableKey={publishableKey}>
      {mode === "login" ? (
        <SignIn routing="hash" signUpUrl="/register" forceRedirectUrl={COMPLETE_PATH} signUpForceRedirectUrl={COMPLETE_PATH} />
      ) : (
        <SignUp routing="hash" signInUrl="/login" forceRedirectUrl={COMPLETE_PATH} signInForceRedirectUrl={COMPLETE_PATH} />
      )}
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
      navigate("/login", { replace: true });
      return;
    }
    // The callback replaces Clerk's own redirect, so this page decides where to go next.
    const closeClerkSession = () => clerk.signOut(() => undefined).catch(() => undefined);
    (async () => {
      try {
        const token = await getToken();
        if (!token) throw new Error("No Clerk session token");
        await clerkLogin(token);
        await closeClerkSession();   // the app's own cookie is the session from here on
        navigate("/", { replace: true });
      } catch (e) {
        await closeClerkSession();
        setError(e instanceof Error ? e.message : "Sign-in failed");
      }
    })();
  }, [isLoaded, isSignedIn, getToken, clerk, clerkLogin, navigate]);

  return (
    <div className="flex min-h-screen items-center justify-center p-6 text-center text-sm text-muted">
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
    </div>
  );
}

/** Route `/auth/complete`: exchange the Clerk session for the app's session. */
export function ClerkCompletePage({ publishableKey }: { publishableKey: string }) {
  return (
    <Provider publishableKey={publishableKey}>
      <CompleteInner />
    </Provider>
  );
}
