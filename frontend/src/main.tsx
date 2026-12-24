import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import "./index.css";
import { AppLayout } from "@/components/layout/AppLayout";
import { PageLoader } from "@/components/ui";
import { AuthProvider, useAuth } from "@/context/AuthContext";
import { ThemeProvider } from "@/context/ThemeContext";
import AuthPage from "@/pages/AuthPage";

const Dashboard = lazy(() => import("@/pages/Dashboard"));
const Goal = lazy(() => import("@/pages/Goal"));
const Learning = lazy(() => import("@/pages/Learning"));
const ModulePage = lazy(() => import("@/pages/ModulePage"));
const LessonPage = lazy(() => import("@/pages/LessonPage"));
const Roadmap = lazy(() => import("@/pages/Roadmap"));
const Projects = lazy(() => import("@/pages/Projects"));
const ProjectDetail = lazy(() => import("@/pages/ProjectDetail"));
const Interview = lazy(() => import("@/pages/Interview"));
const InterviewQuestionPage = lazy(() => import("@/pages/InterviewQuestion"));
const MockSession = lazy(() => import("@/pages/MockSession"));
const CodingLab = lazy(() => import("@/pages/CodingLab"));
const ChallengePage = lazy(() => import("@/pages/ChallengePage"));
const Resources = lazy(() => import("@/pages/Resources"));
const ProgressTracker = lazy(() => import("@/pages/ProgressTracker"));
const Settings = lazy(() => import("@/pages/Settings"));
const VisualLab = lazy(() => import("@/pages/VisualLab"));

const SsoCallbackPage = lazy(() => import("@/components/ClerkGoogle").then((m) => ({ default: m.SsoCallbackPage })));
const GoogleCompletePage = lazy(() => import("@/components/ClerkGoogle").then((m) => ({ default: m.GoogleCompletePage })));

/** Clerk's Google sign-in routes; they need the publishable key from /api/auth/config. */
function ClerkRoute({ page }: { page: "callback" | "complete" }) {
  const { config } = useAuth();
  if (!config) return <PageLoader />;
  if (!config.clerk_publishable_key) return <Navigate to="/login" replace />;
  return page === "callback" ? <SsoCallbackPage publishableKey={config.clerk_publishable_key} /> : <GoogleCompletePage publishableKey={config.clerk_publishable_key} />;
}

function Protected() {
  const { user, loading } = useAuth();
  if (loading) return <PageLoader />;
  if (!user) return <Navigate to="/login" replace />;
  if (user.profile.needs_goal) return <Suspense fallback={<PageLoader />}><Goal /></Suspense>;
  return <AppLayout />;
}

function App() {
  const { user } = useAuth();
  return (
    <Suspense fallback={<PageLoader />}>
      <Routes>
        <Route path="/login" element={user ? <Navigate to="/" replace /> : <AuthPage mode="login" />} />
        <Route path="/sso-callback" element={<ClerkRoute page="callback" />} />
        <Route path="/auth/google-complete" element={<ClerkRoute page="complete" />} />
        <Route path="/register" element={user ? <Navigate to="/" replace /> : <AuthPage mode="register" />} />
        <Route element={<Protected />}>
          <Route index element={<Dashboard />} />
          <Route path="goal" element={<Goal />} />
          <Route path="learn" element={<Learning />} />
          <Route path="learn/module/:slug" element={<ModulePage />} />
          <Route path="learn/topic/:slug" element={<LessonPage />} />
          <Route path="roadmap" element={<Roadmap />} />
          <Route path="visual-lab" element={<VisualLab />} />
          <Route path="projects" element={<Projects />} />
          <Route path="projects/:slug" element={<ProjectDetail />} />
          <Route path="interview" element={<Interview />} />
          <Route path="interview/question/:slug" element={<InterviewQuestionPage />} />
          <Route path="interview/session/:id" element={<MockSession />} />
          <Route path="coding" element={<CodingLab />} />
          <Route path="coding/:slug" element={<ChallengePage />} />
          <Route path="resources" element={<Resources />} />
          <Route path="progress" element={<ProgressTracker />} />
          <Route path="settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </Suspense>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider>
      <AuthProvider>
        <BrowserRouter>
          <App />
        </BrowserRouter>
      </AuthProvider>
    </ThemeProvider>
  </StrictMode>,
);
