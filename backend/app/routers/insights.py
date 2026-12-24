"""Dashboard, adaptive roadmap, progress tracker, global search and resources.

Every number here is computed from the learner's own records – nothing is mocked.
"""
from datetime import date, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import (
    AssessmentAttempt,
    CodingChallenge,
    CodingSubmission,
    DailyActivity,
    InterviewQuestion,
    LearningPath,
    LessonProgress,
    MockInterviewSession,
    Module,
    Project,
    Quiz,
    Resource,
    SkillMastery,
    Topic,
    User,
    UserMilestone,
)
from ..security import get_current_user
from ..services.progress import LEVELS, compute_streak
from ..tracks import INTERVIEW_CATEGORIES, RESOURCE_CATEGORIES, TRACKS, counts_as_lesson, in_tracks, track_lesson_topics, user_track

router = APIRouter(prefix="/api", tags=["insights"])
LEVEL_NAMES = {"not_started": "Not started", "learning": "Learning", "practicing": "Practicing", "proficient": "Proficient", "mastered": "Mastered"}


def _authored_topics(db: Session, user: User) -> list[Topic]:
    """Lessons in the learner's track (lessons reused from another track included)."""
    return track_lesson_topics(db, user_track(user))


def _mastery(db: Session, user_id: int) -> dict[int, SkillMastery]:
    return {m.topic_id: m for m in db.scalars(select(SkillMastery).where(SkillMastery.user_id == user_id))}


def _best_quiz(db: Session, user_id: int) -> dict[int, float]:
    rows = db.execute(select(Quiz.topic_id, AssessmentAttempt.score).join(Quiz, Quiz.id == AssessmentAttempt.quiz_id).where(AssessmentAttempt.user_id == user_id)).all()
    best: dict[int, float] = {}
    for tid, s in rows:
        best[tid] = max(best.get(tid, 0), s)
    return best


def build_roadmap(db: Session, user: User) -> dict:
    profile = user.profile
    mastery = _mastery(db, user.id)
    best = _best_quiz(db, user.id)
    track = user_track(user)
    modules = {m.slug: m for m in db.scalars(select(Module))}
    topics_by_slug = {t.slug: t for t in db.scalars(select(Topic))}
    phases = [p for p in db.scalars(select(LearningPath).order_by(LearningPath.order)) if p.data.get("track", "ai-engineer") == track]
    total_weeks = profile.schedule_months * 4.345

    phase_rows = []
    for ph in phases:
        d = ph.data
        topics: list[Topic] = []
        for ms in d.get("modules", []):
            if ms in modules:
                for t in modules[ms].topics:
                    target = topics_by_slug.get(t.alias_of) if t.alias_of else t
                    if counts_as_lesson(t, target):
                        topics.append(target)
        for ts in d.get("topics", []):
            if ts in topics_by_slug and topics_by_slug[ts].has_lesson:
                topics.append(topics_by_slug[ts])
        seen, uniq = set(), []
        for t in topics:
            if t.id not in seen:
                seen.add(t.id)
                uniq.append(t)
        minutes = sum(t.est_minutes for t in uniq) or 60
        phase_rows.append((ph, d, uniq, minutes))

    # Allocate the chosen schedule across phases proportionally to content volume,
    # with a floor so project/interview phases get real time.
    weights = [max(m, 240) + d.get("extra_minutes", 0) for _, d, _, m in phase_rows]
    wsum = sum(weights) or 1
    cursor = profile.start_date
    today = date.today()
    out = []
    current_found = False
    for (ph, d, topics, minutes), w in zip(phase_rows, weights):
        weeks = total_weeks * w / wsum
        start = cursor
        end = start + timedelta(days=round(weeks * 7))
        cursor = end
        levels = [mastery[t.id].level if t.id in mastery else "not_started" for t in topics]
        done = sum(1 for lv in levels if lv in ("proficient", "mastered"))
        completion = round(100 * done / len(topics), 1) if topics else 0.0
        status = "completed" if topics and done == len(topics) else ("in_progress" if any(lv != "not_started" for lv in levels) else "not_started")
        is_current = False
        if status != "completed" and not current_found and (topics or ph is phase_rows[-1][0]):
            is_current = current_found = True
        behind = status != "completed" and today > end
        remaining_minutes = sum(t.est_minutes for t, lv in zip(topics, levels) if lv not in ("proficient", "mastered"))
        revision = [{"slug": t.slug, "title": t.title, "best": round(best[t.id] * 100)} for t in topics if t.id in best and best[t.id] < 0.7]
        out.append({
            "slug": ph.slug, "order": ph.order, "title": ph.title,
            "objectives": d.get("objectives", []), "estimated": d.get("estimated", ""),
            "prerequisites": d.get("prerequisites", []), "assignments": d.get("assignments", []),
            "mini_projects": d.get("mini_projects", []), "assessment": d.get("assessment", ""),
            "completion_criteria": d.get("completion_criteria", []),
            "start": start.isoformat(), "end": end.isoformat(), "weeks": round(weeks, 1),
            "status": status, "current": is_current, "behind": behind, "completion": completion,
            "remaining_hours": round(remaining_minutes / 60, 1), "revision": revision,
            "topics": [{"slug": t.slug, "title": t.title, "mastery": lv, "minutes": t.est_minutes} for t, lv in zip(topics, levels)],
        })

    # Required weekly pace to finish on time from today.
    remaining_h = sum(p["remaining_hours"] for p in out) + sum(1 for p in out if p["status"] != "completed") * 0
    finish = date.fromisoformat(out[-1]["end"]) if out else today
    weeks_left = max(1.0, (finish - today).days / 7)
    return {
        "track": {"key": track, "title": TRACKS[track]["title"]},
        "schedule_months": profile.schedule_months, "weekly_goal_hours": profile.weekly_goal_hours,
        "start_date": profile.start_date.isoformat(), "finish_date": finish.isoformat(),
        "required_weekly_hours": round(remaining_h / weeks_left, 1), "phases": out,
    }


def recommend_next(db: Session, user: User, roadmap: dict) -> dict | None:
    topics_by_slug = {t.slug: t for t in db.scalars(select(Topic))}
    # 1) revisit a weak topic in the current phase, 2) continue an in-progress lesson, 3) next unstarted lesson.
    for phase in roadmap["phases"]:
        if not phase["current"]:
            continue
        if phase["revision"]:
            r = phase["revision"][0]
            return {"slug": r["slug"], "title": r["title"], "reason": f"Revise: your best quiz score is {r['best']}%", "phase": phase["title"]}
        for t in phase["topics"]:
            if t["mastery"] in ("learning", "practicing"):
                return {"slug": t["slug"], "title": t["title"], "reason": "Continue where you left off", "phase": phase["title"]}
        for t in phase["topics"]:
            if t["mastery"] == "not_started":
                lesson = topics_by_slug[t["slug"]].lesson
                missing = [p for p in (lesson.prerequisites if lesson else []) if p in topics_by_slug]
                return {"slug": t["slug"], "title": t["title"], "reason": "Next lesson in your roadmap", "phase": phase["title"], "prerequisites": missing}
    return None


@router.get("/roadmap")
def roadmap(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    data = build_roadmap(db, user)
    data["recommended"] = recommend_next(db, user, data)
    return data


@router.get("/dashboard")
def dashboard(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    authored = _authored_topics(db, user)
    track = user_track(user)
    mastery = _mastery(db, user.id)
    best = _best_quiz(db, user.id)
    level_counts = {lv: 0 for lv in LEVELS}
    for t in authored:
        level_counts[mastery[t.id].level if t.id in mastery else "not_started"] += 1
    overall = round(sum(mastery[t.id].score if t.id in mastery else 0 for t in authored) / len(authored), 1) if authored else 0

    # Module mastery (topic-wise mastery chart) and skill distribution.
    modules = db.scalars(select(Module).where(Module.track == track).order_by(Module.order)).all()
    by_slug = {t.slug: t for t in db.scalars(select(Topic))}
    module_rows = []
    for m in modules:
        ts = list({tg.id: tg for t in m.topics if counts_as_lesson(t, tg := (by_slug.get(t.alias_of) if t.alias_of else t))}.values())
        if not ts:
            continue
        score = sum(mastery[t.id].score if t.id in mastery else 0 for t in ts) / len(ts)
        module_rows.append({"slug": m.slug, "title": m.title, "score": round(score, 1), "lessons": len(ts),
                            "proficient": sum(1 for t in ts if t.id in mastery and mastery[t.id].level in ("proficient", "mastered"))})

    # Activity.
    current_streak, longest_streak = compute_streak(db, user.id)
    today = date.today()
    act = {a.day: a for a in db.scalars(select(DailyActivity).where(DailyActivity.user_id == user.id, DailyActivity.day >= today - timedelta(days=55)))}
    week = []
    for i in range(6, -1, -1):
        d = today - timedelta(days=i)
        a = act.get(d)
        week.append({"day": d.strftime("%a"), "date": d.isoformat(), "minutes": round((a.seconds if a else 0) / 60, 1),
                     "lessons": a.lessons if a else 0, "quizzes": a.quizzes if a else 0, "problems": a.problems if a else 0})
    weekly_hours = round(sum(w["minutes"] for w in week) / 60, 2)
    weeks = []
    for wk in range(7, -1, -1):
        start = today - timedelta(days=today.weekday() + 7 * wk)
        secs = sum(a.seconds for d, a in act.items() if start <= d < start + timedelta(days=7))
        weeks.append({"week": start.strftime("%d %b"), "hours": round(secs / 3600, 2)})

    # Projects, coding, interview.
    done_ms = set(db.scalars(select(UserMilestone.milestone_id).where(UserMilestone.user_id == user.id)))
    projects = [p for p in db.scalars(select(Project)) if in_tracks(p.data.get("tracks"), track)]
    proj_rows = []
    for p in projects:
        total = len(p.milestones)
        dn = sum(1 for m in p.milestones if m.id in done_ms)
        if dn:
            proj_rows.append({"slug": p.slug, "title": p.title, "done": dn, "total": total})
    projects_completed = sum(1 for p in proj_rows if p["done"] == p["total"])
    solved = len(set(db.scalars(select(CodingSubmission.challenge_id).where(CodingSubmission.user_id == user.id, CodingSubmission.status == "accepted"))))
    total_challenges = sum(1 for c in db.scalars(select(CodingChallenge)) if in_tracks(c.data.get("tracks"), track))
    sessions = db.scalars(select(MockInterviewSession).where(MockInterviewSession.user_id == user.id, MockInterviewSession.status == "finished")).all()
    interview_avg = round(sum(s.overall_score or 0 for s in sessions) / len(sessions), 1) if sessions else None

    # Weak areas: low quiz scores and low interview areas.
    topic_by_id = {t.id: t for t in authored}
    weak = [{"slug": topic_by_id[tid].slug, "title": topic_by_id[tid].title, "score": round(s * 100), "source": "quiz"}
            for tid, s in sorted(best.items(), key=lambda x: x[1]) if s < 0.7 and tid in topic_by_id][:6]
    area_scores: dict[str, list[float]] = {}
    q_cat = {q.id: q for q in db.scalars(select(InterviewQuestion))}
    for s in sessions:
        for r in s.responses:
            q = q_cat.get(r["question_id"])
            if q:
                area_scores.setdefault(q.category, []).append(r["evaluation"]["score"])
    for cat, vals in area_scores.items():
        avg = sum(vals) / len(vals)
        if avg < 6:
            weak.append({"slug": None, "title": f"Interview: {cat}", "score": round(avg * 10), "source": "interview"})

    rm = build_roadmap(db, user)
    level = "Beginner"
    proficient_n = level_counts["proficient"] + level_counts["mastered"]
    if authored:
        ratio = proficient_n / len(authored)
        level = "Advanced" if ratio >= 0.66 else "Intermediate" if ratio >= 0.33 else "Foundation" if ratio >= 0.1 else "Beginner"
    started = [t for t in authored if t.id in mastery]
    recent = db.execute(select(Topic.slug, Topic.title, LessonProgress.last_visited).join(Topic, Topic.id == LessonProgress.topic_id)
                        .where(LessonProgress.user_id == user.id).order_by(LessonProgress.last_visited.desc()).limit(5)).all()
    return {
        "user": {"name": user.name},
        "track": {"key": track, "title": TRACKS[track]["title"]},
        "overall_progress": overall,
        "skill_level": level,
        "lessons_total": len(authored),
        "lessons_started": len(started),
        "level_counts": [{"level": lv, "label": LEVEL_NAMES[lv], "count": c} for lv, c in level_counts.items()],
        "modules": module_rows,
        "streak": {"current": current_streak, "longest": longest_streak},
        "week": week, "weekly_hours": weekly_hours, "weekly_goal_hours": user.profile.weekly_goal_hours, "weeks": weeks,
        "projects": {"completed": projects_completed, "in_progress": proj_rows, "total": len(projects)},
        "coding": {"solved": solved, "total": total_challenges},
        "interview": {"sessions": len(sessions), "average": interview_avg},
        "weak_areas": weak[:8],
        "recommended": recommend_next(db, user, rm),
        "roadmap": [{k: p[k] for k in ("slug", "order", "title", "status", "current", "completion", "end", "behind")} for p in rm["phases"]],
        "recent": [{"slug": s, "title": t, "last_visited": lv.isoformat()} for s, t, lv in recent],
    }


@router.get("/progress")
def progress(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    authored = _authored_topics(db, user)
    mastery = _mastery(db, user.id)
    lp = {p.topic_id: p for p in db.scalars(select(LessonProgress).where(LessonProgress.user_id == user.id))}
    attempts = db.execute(select(AssessmentAttempt, Topic.slug, Topic.title).join(Quiz, Quiz.id == AssessmentAttempt.quiz_id)
                          .join(Topic, Topic.id == Quiz.topic_id).where(AssessmentAttempt.user_id == user.id)
                          .order_by(AssessmentAttempt.created_at)).all()
    modules = {m.id: m.title for m in db.scalars(select(Module))}
    today = date.today()
    activity = db.scalars(select(DailyActivity).where(DailyActivity.user_id == user.id, DailyActivity.day >= today - timedelta(days=181))).all()
    sessions = db.scalars(select(MockInterviewSession).where(MockInterviewSession.user_id == user.id, MockInterviewSession.status == "finished").order_by(MockInterviewSession.started_at)).all()
    subs = db.execute(select(CodingSubmission, CodingChallenge.title, CodingChallenge.slug).join(CodingChallenge, CodingChallenge.id == CodingSubmission.challenge_id)
                      .where(CodingSubmission.user_id == user.id).order_by(CodingSubmission.created_at.desc()).limit(30)).all()
    return {
        "topics": [{
            "slug": t.slug, "title": t.title, "module": modules.get(t.module_id), "chapter": t.chapter,
            "mastery": mastery[t.id].level if t.id in mastery else "not_started",
            "score": mastery[t.id].score if t.id in mastery else 0,
            "time_minutes": round(lp[t.id].time_spent_seconds / 60, 1) if t.id in lp else 0,
            "completed": bool(t.id in lp and lp[t.id].completed),
            "attempts": sum(1 for a, s, _ in attempts if s == t.slug),
            "best": round(max((a.score for a, s, _ in attempts if s == t.slug), default=0) * 100),
        } for t in authored],
        "attempts": [{"topic": title, "slug": s, "score": round(a.score * 100), "date": a.created_at.isoformat()} for a, s, title in attempts],
        "activity": [{"date": a.day.isoformat(), "minutes": round(a.seconds / 60, 1), "count": a.lessons + a.quizzes + a.problems} for a in activity],
        "interviews": [{"id": s.id, "score": s.overall_score, "date": s.started_at.isoformat(), "mode": s.mode} for s in sessions],
        "submissions": [{"title": title, "slug": slug, "status": s.status, "passed": s.passed, "total": s.total, "date": s.created_at.isoformat()} for s, title, slug in subs],
    }


@router.get("/search")
def search(q: str = Query(min_length=1, max_length=100), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    terms = [t for t in q.lower().split() if t]

    def j(items) -> str:
        return " ".join(str(i) for i in (items or []) if i is not None)

    def score(*fields: str) -> int:
        hay = [str(f).lower() for f in fields if f]
        s = 0
        for term in terms:
            hits = [h for h in hay if term in h]
            if not hits:
                return 0
            s += 3 if term in hay[0] else 1
        return s

    track = user_track(user)
    results = []
    for t in track_lesson_topics(db, track):
        extra = j(t.lesson.tags) + " " + t.lesson.summary if t.lesson else ""
        sc = score(t.title, t.chapter, t.module.title, extra)
        if sc:
            results.append({"type": "concept", "title": t.title, "subtitle": f"{t.module.title} · {t.chapter}", "url": f"/learn/topic/{t.alias_of or t.slug}", "score": sc + (2 if t.has_lesson else 0)})
    for p in db.scalars(select(Project)):
        if not in_tracks(p.data.get("tracks"), track):
            continue
        sc = score(p.title, p.summary, j(p.data.get("stack")))
        if sc:
            results.append({"type": "project", "title": p.title, "subtitle": f"{p.tier.title()} project", "url": f"/projects/{p.slug}", "score": sc})
    for iq in db.scalars(select(InterviewQuestion).where(InterviewQuestion.category.in_(INTERVIEW_CATEGORIES[track]))):
        sc = score(iq.question, iq.subcategory, iq.category)
        if sc:
            results.append({"type": "interview", "title": iq.question[:140], "subtitle": f"Interview · {iq.subcategory}", "url": f"/interview/question/{iq.slug}", "score": sc})
    for c in db.scalars(select(CodingChallenge)):
        if not in_tracks(c.data.get("tracks"), track):
            continue
        sc = score(c.title, c.category, j(c.data.get("tags")))
        if sc:
            results.append({"type": "coding", "title": c.title, "subtitle": f"Coding · {c.category} · {c.difficulty}", "url": f"/coding/{c.slug}", "score": sc})
    for r in db.scalars(select(Resource).where(Resource.category.in_(RESOURCE_CATEGORIES[track]))):
        sc = score(r.title, r.description, j(r.tags))
        if sc:
            results.append({"type": "resource", "title": r.title, "subtitle": f"{r.source_type.title()} · {r.category}", "url": r.url, "external": True, "score": sc})
    results.sort(key=lambda r: -r["score"])
    return results[:40]


@router.get("/resources")
def resources(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Resource).where(Resource.category.in_(RESOURCE_CATEGORIES[user_track(user)])).order_by(Resource.category, Resource.title)).all()
    return [{"slug": r.slug, "title": r.title, "url": r.url, "category": r.category, "source_type": r.source_type,
             "description": r.description, "tags": r.tags} for r in rows]
