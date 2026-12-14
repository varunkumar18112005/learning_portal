# AI Engineer Mastery Hub

**Live site:** https://learning-portal-yumq.onrender.com

A full-stack, self-contained learning platform that takes someone from zero to industry-ready **AI Engineer** or **Data Analyst** — two complete career tracks, each with its own curriculum, roadmap, projects, coding challenges and interview preparation. Everything you need to learn is on the site itself: an in-depth written lesson for every topic, with runnable code and interactive simulations; a coding lab with real in-browser execution; portfolio projects with milestones; interview preparation with a mock-interview simulator; and progress tracking based on evidence, not page views.

- **Frontend:** React 18 · TypeScript · Vite · Tailwind CSS v4 · Recharts · CodeMirror · KaTeX
- **Backend:** FastAPI · SQLAlchemy 2 · PostgreSQL (SQLite fallback for local dev) · JWT cookie auth
- **No external AI services or API keys** — all content is authored and stored in the repository

---

## Features

| Area | What it does |
|---|---|
| **Two career tracks** | Pick *AI Engineer* (or ML/GenAI engineer, data/applied scientist) or *Data Analyst* when you register or in Settings. Your track drives the dashboard, roadmap, recommended lessons, projects and coding challenges; the Learning, Projects and Coding pages also let you browse the other track. |
| **Dashboard** | Overall mastery, recommended next lesson, weekly hours vs goal, streaks, module mastery chart, skill distribution, 8-week activity, weak areas, coding/interview/project stats. Everything is computed from your own activity; a new account shows zeros. |
| **Learning** | **AI Engineer:** 10 modules and 255 lessons. **Data Analyst:** 10 modules and 78 lessons — 50 written for analysts (Excel/Sheets, analytics SQL, statistics and A/B testing, pandas, visualisation and storytelling, Power BI, Power Query, DAX, Tableau, KPIs, cohorts, funnels, RFM, unit economics, forecasting, analytics engineering, governance, career skills) plus shared lessons such as Python, EDA and data cleaning. Every topic has an in-depth lesson (alias entries open the shared lesson). Each lesson follows one clear structure: overview → why it matters → intuition → how it works (technical detail, maths and code sketches) → worked example → **runnable Python** whose printed results are real → common mistakes → summary, followed by practice problems with solutions, interview questions with model answers, and a **graded quiz**. Lessons show difficulty, reading time, prerequisites and the next topic, plus notes and bookmarks. |
| **Mastery** | Levels: not started → learning → practicing → proficient → mastered. Opening or reading a lesson can only reach *learning/practicing*. **Proficient** needs a completed lesson and ≥ 70% on its assessment; **Mastered** needs two consecutive ≥ 90% attempts (or ≥ 90% plus an accepted coding challenge on that topic). Evidence score = 25% reading + 60% best quiz + 15% coding. |
| **Roadmap** | Track-specific phases (10 for AI Engineer, 7 for Data Analyst) on an adaptive 3/6/9/12-month schedule from your start date and weekly hours: phases with objectives, assignments, revision and checkpoints, and the required weekly hours to finish on time. |
| **Visual Lab** | 25 interactive visualisations, including matrix transforms, PCA, a 3-D gradient-descent surface, optimizer race, Bayes, bias–variance, decision trees, random forest, k-means, ROC, a neural network with backprop, convolution, attention heatmaps, a RAG pipeline and an agent loop. |
| **Coding Lab** | 39 challenges: 25 for AI Engineers (20 Python incl. NumPy/pandas/ML-from-scratch/LLM utilities, 5 SQL) and 20 for Data Analysts (13 SQL and 7 pandas/statistics, incl. pivots, merge audits, RFM, YoY growth and an A/B test; 6 are shared with the AI track). Code runs **for real** in the browser — Python in Pyodide, SQL in sql.js — inside Web Workers with timeouts, graded against hidden tests. Submissions are stored. |
| **Projects** | 16 portfolio projects — 10 AI Engineer (beginner → research) and 6 Data Analyst (Excel dashboard, e-commerce SQL, A/B test, BI KPI dashboard, retention/RFM, GA4 funnel) — each with 18 sections (problem, dataset, architecture, folder structure, step-by-step build, code, testing, metrics, deployment, README template, resume bullets, interview Q&A…) and trackable milestones. |
| **Interview Prep** | 79 questions with model answers and graded key points across Python, math, ML, DL, GenAI, MLOps, HR/STAR and four analyst categories (SQL for analytics, statistics & experimentation, business cases, visualisation & BI), plus 7 full system-design cases (requirements → architecture → scaling → monitoring → trade-offs). The mock interview has 8 role tracks (including Junior Data Analyst and Data Analyst), optional timing, per-answer evaluation and a final weakness analysis. |
| **Resources** | 89 curated links (including Data Analytics and BI & Visualization sections) (official docs, courses, papers, books) filterable by category and source type. |
| **Search** | Ctrl/⌘ + K across concepts, lessons, projects, challenges, interview questions and resources. |
| **Auth & settings** | Email/password sign-in plus **Continue with Google** through [Clerk](https://clerk.com) (Clerk handles the Google step; the backend verifies the Clerk session token and issues the app's own session, linking to an existing account with the same verified email), target role (track), profile, schedule, weekly goal, dark/light theme. |
| **Motion** | Buttons press and lift with a ripple on click, cards rise on hover, pages fade in and lists stagger in. All motion is disabled automatically when the OS requests reduced motion. |

### What is honest about the system

- **Code execution is real.** Nothing is simulated: the output you see comes from CPython (Pyodide/WebAssembly) or SQLite (sql.js). Code that needs libraries unavailable in the browser (PyTorch, Transformers, LangChain, etc.) is shown as a read-only snippet labelled *run locally* instead of being faked.
- **User code never runs on the server.** It runs in a sandboxed Web Worker in the learner's own browser, and a run that hangs is killed by terminating the worker.
- **No external AI calls.** There is no chatbot and no LLM API; interview answers are scored by a transparent key-point rubric that shows which points you covered.
- **No placeholder lessons.** Every topic's lesson is fully written, and `backend/scripts/check_lessons.py` validates the front-matter and links and executes every runnable code block.

---

## Architecture

```
┌──────────────────────────── Browser ─────────────────────────────┐
│ React SPA (Vite)                                                  │
│   pages/ · components/ · viz/ (25 simulations)                    │
│   workers/python.worker.ts  ← Pyodide (CPython in WASM)           │
│   workers/sql.worker.ts     ← sql.js (SQLite in WASM)             │
└───────────────┬───────────────────────────────────────────────────┘
                │ /api/*  (httpOnly JWT cookie)
┌───────────────▼───────────────────────────────────────────────────┐
│ FastAPI                                                            │
│   routers: auth · curriculum · coding · projects · interview ·     │
│            insights (dashboard, roadmap, progress, search,         │
│            resources)                                              │
│   services: progress/mastery · evaluator (key-point rubric)        │
│   content_loader: upserts /content (YAML + Markdown) at startup    │
└───────────────┬──────────────────────────────┬────────────────────┘
                │ SQLAlchemy
        PostgreSQL / SQLite
```

**Content as code.** All learning material lives in version-controlled files under `backend/content/`:

```
backend/content/
├── curriculum.yaml          # modules → chapters → topics (+ aliases)
├── lessons/*.md             # authored lessons: YAML front-matter + "## [key] Title" sections
├── coding/{python,sql}.yaml # challenges with starter code, hidden tests, solutions
├── projects/*.yaml          # portfolio projects (18 sections + milestones)
├── interview/*.yaml         # questions, model answers, key points, system-design cases
└── resources.yaml
```

On startup the loader upserts everything by slug, so editing a file and restarting the API updates the platform without migrations. User data is never touched by reloads.

**Lesson format** (`backend/content/lessons/<slug>.md`):

```markdown
---
slug: pca
summary: …
difficulty: intermediate
minutes: 70
prerequisites: [eigenvalues-eigenvectors, svd]
visualizations: [pca]
next: svd
practice: [{q: …, solution: …}]
interview: [{q: …, a: …}]
quiz:
  - {kind: mcq, prompt: …, options: […], answer: 1, explanation: …}
  - {kind: numeric, prompt: …, answer: 0.9, tolerance: 0.001, explanation: …}
---
## [overview] Overview
…
## [why] Why this matters
## [intuition] The intuition
## [technical] How it works          (```pysnippet blocks = illustrative, not run)
## [example] Worked example
## [python] In code
```python
…runnable in the browser (NumPy, pandas, scikit-learn, matplotlib)…
```
## [mistakes] Common mistakes
## [summary] Key takeaways
```

Embed a visualisation anywhere with `::viz[id]`; ids listed in `visualizations` that are not embedded inline are shown automatically after the intuition section.

---

## Getting started (local development)

Prerequisites: **Python 3.11+**, **Node 20+**. PostgreSQL is optional locally.

### 1. Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env  — then edit it
uvicorn app.main:app --reload --port 8000
```

API docs: <http://localhost:8000/api/docs>

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api` to the backend on port 8000. Register an account to start.

### 3. Tests

```powershell
cd backend
python -m pytest -q
```

The suite (21 tests) runs against a temporary SQLite database with the real content loaded. It covers:
- auth, profile validation and protection of every route;
- the empty dashboard for a new user, and the rule that reading alone never grants mastery;
- quiz grading, including that answers are never sent to the client;
- coding submissions;
- rubric interview evaluation and mock sessions, including isolation between users and UTC timestamps;
- project milestones, search and resources, and that the removed tutor endpoints no longer exist.

```powershell
cd frontend
npm run build      # type-checks (tsc -b) and builds
```

Validate lesson content (front-matter, quiz answers, links, visualisation ids, and execution of every runnable block):

```powershell
python backend/scripts/check_lessons.py            # all lessons, or pass slugs to check a few
```

---

## Environment variables (`backend/.env`)

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | SQLite file in `backend/data/` | e.g. `postgresql+psycopg://user:pass@host:5432/aihub` |
| `JWT_SECRET` | dev placeholder | **Required in production** (≥ 32 chars). The server refuses to start in production with the default. |
| `ENVIRONMENT` | `development` | Set `production` in deployments. |
| `COOKIE_SECURE` | `false` | `true` behind HTTPS. |
| `CORS_ORIGINS` | `http://localhost:5173,…` | Comma-separated allowed origins. |
| `CLERK_PUBLISHABLE_KEY` | — | Clerk publishable key; with the secret key, shows **Continue with Google** on the login page. |
| `CLERK_SECRET_KEY` | — | Clerk secret key, used only by the backend to verify session tokens and read the verified email. |
| `GOOGLE_CLIENT_ID` | — | Legacy direct Google Identity Services button (used only when Clerk isn't configured). |

---

## Database

SQLAlchemy models live in `backend/app/models.py`. Tables are created on startup (`Base.metadata.create_all`), which suits this project's additive schema. Introduce Alembic before making destructive schema changes in production.

- **Content tables** (seeded from files): `modules`, `topics`, `lessons`, `quizzes`, `questions`, `coding_challenges`, `projects`, `project_milestones`, `interview_questions`, `resources`.
- **User tables:** `users`, `user_profiles`, `learning_paths`, `lesson_progress`, `skill_mastery`, `assessment_attempts`, `coding_submissions`, `user_milestones`, `mock_interview_sessions`, `notes`, `bookmarks`, `daily_activity`.

All timestamps are stored and returned as timezone-aware UTC.

---

## API overview

Interactive OpenAPI docs are served at `/api/docs`. Main groups:

| Prefix | Endpoints |
|---|---|
| `/api/auth` | `POST register · login · clerk · google · logout`, `GET/PATCH me`, `GET config` |
| `/api` | `GET tracks`, `GET modules?track=`, `GET topics/{slug}`, `POST topics/{slug}/progress`, `GET/POST topics/{slug}/quiz`, notes & bookmarks |
| `/api/challenges` | `GET ?track=`, `GET {slug}`, `POST {slug}/submissions` |
| `/api/projects` | `GET ?track=`, `GET {slug}`, `POST {slug}/milestones/{key}` |
| `/api/interview` | `GET meta · questions · questions/{slug}`, `POST questions/{slug}/evaluate`, `POST sessions`, `POST sessions/{id}/answer · finish` |
| `/api` (insights) | `GET dashboard · roadmap · progress · search · resources` |

---

## Deployment

### One-click on Render (recommended)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/varunkumar18112005/learning_portal)

`render.yaml` is a Render Blueprint: it creates a Docker web service (FastAPI serving the built React app) and a PostgreSQL database, generates `JWT_SECRET`, and wires `DATABASE_URL` automatically. After the first deploy:

- If Render gives your service a different URL than `https://learning-portal-yumq.onrender.com`, update `CORS_ORIGINS` to match.
- Google sign-in: set `CLERK_PUBLISHABLE_KEY` and `CLERK_SECRET_KEY` (Environment tab) from your Clerk application, then redeploy. Development keys work on the `onrender.com` URL but show Clerk's development badge and have user limits; Clerk production keys need a domain you own.
- Free-plan notes: the web service sleeps after inactivity (the first request then takes up to a minute), and Render's free PostgreSQL is time-limited — upgrade the database or point `DATABASE_URL` at another managed Postgres (e.g. Neon or Supabase) to keep user data long-term.

### Docker Compose (self-hosted)

The repository ships a production image that builds the frontend and serves it from FastAPI on one origin, plus Postgres via Docker Compose:

```powershell
$env:JWT_SECRET = python -c "import secrets; print(secrets.token_urlsafe(48))"
docker compose up --build
```

The app is then at <http://localhost:8000>. For a real deployment:

- Put it behind HTTPS (a reverse proxy or a platform load balancer) and set `COOKIE_SECURE=true` and `CORS_ORIGINS` to your domain.
- Use a managed PostgreSQL and set `DATABASE_URL`.
- Store `JWT_SECRET`, `CLERK_SECRET_KEY` and `GOOGLE_CLIENT_ID` in the platform's secret manager.
- Add your domain to the Google OAuth client's authorised JavaScript origins.
- Pyodide and sql.js assets load from jsDelivr; self-host them if your CSP or network requires it.

## Security notes

- Passwords are hashed with bcrypt; sessions are signed JWTs in an httpOnly, `SameSite=Lax` cookie.
- Every user-data query is scoped to the authenticated user (covered by tests).
- Quiz answers and hidden test expectations are graded server-side or held in the worker. Model answers for mock interviews stay hidden until the session ends.
- Learner code runs only in the learner's browser sandbox (WASM inside a Web Worker), never on the server.

## Extending the content

- **Lesson:** add `backend/content/lessons/<topic-slug>.md` (the slug must exist in `curriculum.yaml`) and restart the API.
- **Track content:** modules in `curriculum.yaml` carry `track: ai-engineer | data-analyst`; projects and challenges list `tracks: [...]` (omitted = AI Engineer only).
- **Challenge:** append to a file in `content/coding/` (`python.yaml`, `sql.yaml`, `analyst_sql.yaml`, `analyst_python.yaml`). Python tests use `{call, expected, tol}` or a `code` assertion; SQL tests use `setup` and `expected_rows`.
- **Visualisation:** add a component in `frontend/src/viz/` and register it in `viz/registry.tsx`; embed it in a lesson with `::viz[id]`.
- After editing lessons, run `python backend/scripts/check_lessons.py <slug>` to validate them and execute their code.

All 305 curriculum topics (255 AI Engineer + 50 Data Analyst) have authored lessons.
