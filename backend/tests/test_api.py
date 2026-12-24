"""End-to-end API tests for the main platform flows."""
from sqlalchemy import select

from app.database import SessionLocal
from app.models import CodingChallenge, Question, Quiz, Topic


def correct_answers(slug: str) -> dict[int, object]:
    with SessionLocal() as db:
        topic = db.scalar(select(Topic).where(Topic.slug == slug))
        quiz = db.scalar(select(Quiz).where(Quiz.topic_id == topic.id))
        out = {}
        for q in db.scalars(select(Question).where(Question.quiz_id == quiz.id)):
            if q.kind == "mcq":
                out[q.id] = q.answer["index"]
            elif q.kind == "numeric":
                out[q.id] = q.answer["value"]
            else:
                out[q.id] = " ".join(q.answer.get("keywords", []))
        return out


# ───────── auth ─────────
def test_health(anon):
    assert anon.get("/api/health").json() == {"status": "ok"}


def test_protected_routes_require_auth(anon):
    for path in ["/api/dashboard", "/api/modules", "/api/challenges", "/api/interview/questions", "/api/progress"]:
        assert anon.get(path).status_code == 401, path


def test_register_login_logout(anon, make_client):
    make_client("alice@example.com")
    assert anon.post("/api/auth/register", json={"email": "alice@example.com", "password": "another-pass", "name": "A"}).status_code == 409
    assert anon.post("/api/auth/login", json={"email": "alice@example.com", "password": "wrong-password"}).status_code == 401
    r = anon.post("/api/auth/login", json={"email": "ALICE@example.com", "password": "correct-horse-1"})
    assert r.status_code == 200
    assert anon.get("/api/auth/me").json()["email"] == "alice@example.com"
    anon.post("/api/auth/logout")
    assert anon.get("/api/auth/me").status_code == 401


def test_short_password_rejected(anon):
    assert anon.post("/api/auth/register", json={"email": "bob@example.com", "password": "short", "name": "B"}).status_code == 422


def test_google_not_configured(anon):
    assert anon.post("/api/auth/google", json={"credential": "x"}).status_code == 501


def test_config_never_exposes_secrets(anon):
    cfg = anon.get("/api/auth/config").json()
    assert set(cfg) == {"google_client_id", "clerk_publishable_key"}   # both are public identifiers
    assert not any("secret" in k for k in cfg) and not any(str(v).startswith("sk_") for v in cfg.values())


def test_profile_validation(client):
    assert client.patch("/api/auth/me", json={"schedule_months": 2}).status_code == 422
    r = client.patch("/api/auth/me", json={"schedule_months": 6, "weekly_goal_hours": 12})
    assert r.status_code == 200
    assert client.get("/api/roadmap").json()["schedule_months"] == 6


# ───────── dashboard has no fake data ─────────
def test_new_user_dashboard_is_empty(client):
    d = client.get("/api/dashboard").json()
    assert d["overall_progress"] == 0
    assert d["streak"]["current"] == 0 if isinstance(d["streak"], dict) else d["streak"] == 0
    assert d["projects"]["completed"] == 0
    assert d["recent"] == []
    assert d["lessons_started"] == 0


# ───────── curriculum ─────────
def test_modules_and_lessons(client):
    modules = client.get("/api/modules").json()
    assert len(modules) == 10
    t = client.get("/api/topics/self-attention").json()
    lesson = t["lesson"]
    keys = [s["key"] for s in lesson["sections"]]
    for k in ["overview", "math", "derivation", "example", "simulation", "simple", "python_full", "mistakes", "summary", "research"]:
        assert k in keys
    assert lesson["has_quiz"] and lesson["practice"] and lesson["interview"]
    assert client.get("/api/topics/does-not-exist").status_code == 404


def test_opening_and_reading_does_not_grant_mastery(client):
    for key in ["overview", "problem", "why", "easy", "technical", "math", "summary"]:
        r = client.post("/api/topics/pca/progress", json={"section": key, "seconds": 60})
    assert r.json()["mastery"] == "learning"
    r = client.post("/api/topics/pca/progress", json={"completed": True})
    assert r.json()["mastery"] == "practicing"     # completed reading but no assessment evidence


def test_quiz_grading_and_mastery(client):
    quiz = client.get("/api/topics/bayes-theorem/quiz").json()
    assert "answer" not in quiz["questions"][0]       # answers are never sent to the client
    wrong = client.post("/api/topics/bayes-theorem/quiz", json={"answers": {}}).json()
    assert wrong["score"] == 0 and wrong["revise"]
    client.post("/api/topics/bayes-theorem/progress", json={"completed": True})
    good = correct_answers("bayes-theorem")
    r1 = client.post("/api/topics/bayes-theorem/quiz", json={"answers": good}).json()
    assert r1["score"] == 1.0 and r1["mastery"] == "proficient"
    r2 = client.post("/api/topics/bayes-theorem/quiz", json={"answers": good}).json()
    assert r2["mastery"] == "mastered"      # two consecutive ≥90% attempts after completing the lesson
    d = client.get("/api/dashboard").json()
    assert d["overall_progress"] > 0


def test_numeric_tolerance(client):
    with SessionLocal() as db:
        q = db.scalar(select(Question).where(Question.kind == "numeric", Question.prompt.like("%sigmoid derivative%")))
    from app.routers.curriculum import grade_question
    assert grade_question(q, "0.2505") and not grade_question(q, "0.3") and not grade_question(q, "abc")


def test_notes_roundtrip(client):
    assert client.put("/api/notes/numpy", json={"content": "broadcast from the right"}).status_code == 200
    assert client.get("/api/notes/numpy").json()["content"] == "broadcast from the right"


# ───────── coding ─────────
def test_challenges_and_submission(client):
    items = client.get("/api/challenges").json()
    assert len(items) >= 25
    ch = client.get("/api/challenges/two-sum").json()
    assert ch["tests"] and ch["starter"]
    bad = client.post("/api/challenges/two-sum/submissions", json={"code": "x", "passed": 1, "total": 3, "status": "hacked"})
    assert bad.status_code == 422
    ok = client.post("/api/challenges/two-sum/submissions", json={"code": "def two_sum(a, t): ...", "passed": 3, "total": 3, "status": "accepted"})
    assert ok.status_code in (200, 201)
    assert client.get("/api/dashboard").json()["coding"]["solved"] == 1


def test_sql_challenges_have_expected_rows():
    with SessionLocal() as db:
        sql = list(db.scalars(select(CodingChallenge).where(CodingChallenge.language == "sql")))
    assert len(sql) == 14   # 5 AI-track + 9 analyst SQL challenges
    assert all(c.data.get("setup") and c.data.get("expected_rows") for c in sql)


# ───────── interview ─────────
def test_interview_rubric_evaluation(client):
    qs = client.get("/api/interview/questions").json()
    assert len(qs) >= 50
    slug = next(q["slug"] for q in qs if q["category"] == "ml")
    full = client.get(f"/api/interview/questions/{slug}").json()
    empty = client.post(f"/api/interview/questions/{slug}/evaluate", json={"answer": "I don't know"}).json()
    good = client.post(f"/api/interview/questions/{slug}/evaluate", json={"answer": full["answer"]}).json()
    assert good["method"] == "rubric"
    assert good["score"] > empty["score"]


def test_system_design_cases(client):
    qs = client.get("/api/interview/questions", params={"category": "system_design"}).json()
    assert len(qs) == 7
    detail = client.get(f"/api/interview/questions/{qs[0]['slug']}").json()
    assert "architecture" in (detail.get("details") or {})


def test_mock_session_flow_and_isolation(client, make_client):
    s = client.post("/api/interview/sessions", json={"mode": "ai_engineer", "count": 3, "timed": True, "seconds_per_question": 60}).json()
    assert len(s["questions"]) == 3 and s["time_limit_seconds"] == 180
    assert s["started_at"].endswith("+00:00")     # browsers must not read it as local time
    assert client.get(f"/api/interview/sessions/{s['id']}").json()["started_at"].endswith("+00:00")
    qid = s["questions"][0]["id"]
    r = client.post(f"/api/interview/sessions/{s['id']}/answer", json={"question_id": qid, "answer": "embeddings retrieval evaluation latency", "seconds": 30})
    assert r.status_code == 200
    assert client.post(f"/api/interview/sessions/{s['id']}/answer", json={"question_id": 999999, "answer": "x"}).status_code == 400
    fin = client.post(f"/api/interview/sessions/{s['id']}/finish").json()
    assert fin["status"] == "finished" and "analysis" in fin
    other = make_client("eve@example.com")
    assert other.get(f"/api/interview/sessions/{s['id']}").status_code == 404


# ───────── projects, search, resources ─────────
def test_project_milestones(client):
    projects = client.get("/api/projects").json()
    assert len(projects) >= 10
    p = client.get(f"/api/projects/{projects[0]['slug']}").json()
    key = p["milestones"][0]["key"]
    assert client.post(f"/api/projects/{projects[0]['slug']}/milestones/{key}", json={"completed": True, "notes": "done"}).status_code == 200
    assert client.post(f"/api/projects/{projects[0]['slug']}/milestones/nope", json={"completed": True}).status_code == 404
    proj = client.get("/api/dashboard").json()["projects"]
    assert any(r.get("slug") == projects[0]["slug"] for r in proj["in_progress"])


def test_search_and_resources(client):
    res = client.get("/api/search", params={"q": "attention"}).json()
    assert any("attention" in (r.get("title", "").lower()) for r in res)
    resources = client.get("/api/resources").json()
    items = resources if isinstance(resources, list) else resources.get("items", [])
    assert len(items) >= 50 and all(i["url"].startswith("https://") for i in items)


def test_tutor_removed(client):
    assert client.get("/api/tutor/status").status_code == 404


# ───────── learning tracks ─────────
def test_tracks_listing_and_default(client):
    tracks = {t["key"]: t for t in client.get("/api/tracks").json()}
    assert set(tracks) == {"ai-engineer", "data-analyst"}
    assert tracks["ai-engineer"]["current"] and not tracks["data-analyst"]["current"]
    assert tracks["data-analyst"]["lessons"] >= 50


def test_data_analyst_track_filters_content(client):
    assert client.patch("/api/auth/me", json={"target_role": "data_analyst"}).status_code == 200
    tracks = {t["key"]: t for t in client.get("/api/tracks").json()}
    assert tracks["data-analyst"]["current"]

    modules = client.get("/api/modules").json()
    assert len(modules) == 10 and all(m["track"] == "data-analyst" for m in modules)
    assert all(m["track"] == "ai-engineer" for m in client.get("/api/modules", params={"track": "ai-engineer"}).json())

    lesson = client.get("/api/topics/sql-window-functions").json()["lesson"]
    assert lesson["has_quiz"] and lesson["practice"] and lesson["interview"]

    projects = client.get("/api/projects").json()
    assert projects and all("data-analyst" in p["tracks"] for p in projects)
    slugs = {c["slug"] for c in client.get("/api/challenges").json()}
    assert "stats-da-ab-test" in slugs and "two-sum" not in slugs

    phases = client.get("/api/roadmap").json()["phases"]
    assert phases and all(p["slug"].startswith("da-") for p in phases)


def test_unknown_role_rejected_or_defaults(client):
    r = client.patch("/api/auth/me", json={"target_role": "astronaut"})
    if r.status_code == 200:
        assert {t["key"] for t in client.get("/api/tracks").json() if t["current"]} == {"ai-engineer"}
    else:
        assert r.status_code == 422


def test_interview_resources_and_search_follow_the_track(client):
    ai_cats = {c["key"] for c in client.get("/api/interview/meta").json()["categories"]}
    assert "genai" in ai_cats and "bi_viz" not in ai_cats
    client.patch("/api/auth/me", json={"target_role": "data_analyst"})
    meta = client.get("/api/interview/meta").json()
    assert {c["key"] for c in meta["categories"]} == {"sql_analytics", "statistics", "analytics", "bi_viz", "behavioral"}
    assert {m["key"] for m in meta["modes"]} == {"junior_analyst", "data_analyst"}
    assert not {"dl", "genai", "mlops"} & {q["category"] for q in client.get("/api/interview/questions").json()}
    resources = client.get("/api/resources").json()
    assert resources and not {"MLOps", "Deep Learning"} & {r["category"] for r in resources}
    found = client.get("/api/search", params={"q": "transformer"}).json()
    assert not any(r["url"].endswith("/transformer-architecture") for r in found)
    assert client.get("/api/search", params={"q": "window functions"}).json()
