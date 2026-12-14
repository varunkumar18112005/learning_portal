"""Modules, topics, lessons, quizzes, notes and bookmarks."""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..database import get_db
from ..models import AssessmentAttempt, Bookmark, LessonProgress, Module, Note, Quiz, SkillMastery, Topic, User
from ..security import get_current_user
from ..services.progress import record_activity, recompute_mastery

from ..tracks import TRACKS, counts_as_lesson, resolve_track, track_lesson_topics, user_track

router = APIRouter(prefix="/api", tags=["curriculum"])


def mastery_map(db: Session, user_id: int) -> dict[int, SkillMastery]:
    return {m.topic_id: m for m in db.scalars(select(SkillMastery).where(SkillMastery.user_id == user_id))}


def topic_by_slug(db: Session, slug: str) -> Topic:
    topic = db.scalar(select(Topic).where(Topic.slug == slug))
    if not topic:
        raise HTTPException(404, "Topic not found")
    return topic


def lesson_topics(db: Session) -> dict[str, Topic]:
    return {t.slug: t for t in db.scalars(select(Topic))}


@router.get("/tracks")
def list_tracks(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    mine = user_track(user)
    return [{"key": k, **v, "current": k == mine, "lessons": len(track_lesson_topics(db, k))} for k, v in TRACKS.items()]


@router.get("/modules")
def list_modules(track: str | None = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    stmt = select(Module).options(selectinload(Module.topics)).order_by(Module.order)
    if track != "all":                                   # "all" is used to look up any module by slug
        stmt = stmt.where(Module.track == resolve_track(user, track))
    modules = db.scalars(stmt).all()
    mastery = mastery_map(db, user.id)
    all_topics = lesson_topics(db)
    out = []
    for m in modules:
        chapters: dict[str, list] = {}
        for t in m.topics:
            target = all_topics.get(t.alias_of) if t.alias_of else t
            ms = mastery.get(target.id) if target else None
            chapters.setdefault(t.chapter, []).append({
                "slug": t.slug,
                "title": t.title,
                "has_lesson": bool(target and target.has_lesson),
                "counts": counts_as_lesson(t, target),
                "alias_of": t.alias_of,
                "minutes": target.est_minutes if target else t.est_minutes,
                "mastery": ms.level if ms else "not_started",
                "score": ms.score if ms else 0,
            })
        authored = [x for ch in chapters.values() for x in ch if x.pop("counts")]
        out.append({
            "track": m.track,
            "slug": m.slug,
            "title": m.title,
            "description": m.description,
            "icon": m.icon,
            "order": m.order,
            "topic_count": len(m.topics),
            "lesson_count": len(authored),
            "progress": round(sum(x["score"] for x in authored) / len(authored), 1) if authored else 0,
            "chapters": [{"title": k, "topics": v} for k, v in chapters.items()],
        })
    return out


@router.get("/topics/{slug}")
def get_topic(slug: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    topic = topic_by_slug(db, slug)
    if topic.alias_of:
        return {"redirect": topic.alias_of}
    module = topic.module
    lesson = topic.lesson
    mastery = mastery_map(db, user.id).get(topic.id)
    progress = db.scalar(select(LessonProgress).where(LessonProgress.user_id == user.id, LessonProgress.topic_id == topic.id))
    topics = lesson_topics(db)

    def ref(s: str | None):
        if not s or s not in topics:
            return None
        t = topics[s]
        return {"slug": t.slug, "title": t.title, "has_lesson": t.has_lesson or bool(t.alias_of)}

    # Prev/next walk the whole curriculum, skipping topics whose lesson isn't written yet.
    ordered = sorted((t for t in topics.values() if t.has_lesson and not t.alias_of and t.module.track == module.track),
                     key=lambda t: (t.module.order, t.order))
    pos = next((i for i, t in enumerate(ordered) if t.id == topic.id), None)
    prev_t = ordered[pos - 1] if pos is not None and pos > 0 else None
    next_t = ordered[pos + 1] if pos is not None and pos + 1 < len(ordered) else None
    base = {
        "slug": topic.slug,
        "title": topic.title,
        "chapter": topic.chapter,
        "module": {"slug": module.slug, "title": module.title, "track": module.track},
        "minutes": topic.est_minutes,
        "has_lesson": topic.has_lesson,
        "mastery": mastery.level if mastery else "not_started",
        "score": mastery.score if mastery else 0,
        "progress": {
            "sections_read": progress.sections_read if progress else [],
            "completed": bool(progress and progress.completed),
            "time_spent_seconds": progress.time_spent_seconds if progress else 0,
        },
        "prev": ref(prev_t.slug) if prev_t else None,
        "following": ref(next_t.slug) if next_t else None,
    }
    if not lesson:
        return {**base, "lesson": None}
    quiz = db.scalar(select(Quiz).where(Quiz.topic_id == topic.id))
    structured = next((s.get("data", {}) for s in lesson.sections if s["key"] == "_structured"), {})
    base["lesson"] = {
        "summary": lesson.summary,
        "difficulty": lesson.difficulty,
        "tags": lesson.tags,
        "prerequisites": [r for r in (ref(p) for p in lesson.prerequisites) if r],
        "visualizations": lesson.visualizations,
        "next": (lambda r: r if r and r["has_lesson"] else None)(ref(lesson.next_slug)),
        "sections": [s for s in lesson.sections if s["key"] != "_structured"],
        "practice": structured.get("practice", []),
        "interview": structured.get("interview", []),
        "has_quiz": quiz is not None,
    }
    return base


class ProgressIn(BaseModel):
    section: str | None = None
    seconds: int = Field(default=0, ge=0, le=3600)
    completed: bool | None = None


@router.post("/topics/{slug}/progress")
def update_progress(slug: str, body: ProgressIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    topic = topic_by_slug(db, slug)
    if not topic.has_lesson:
        raise HTTPException(400, "This topic has no lesson yet")
    progress = db.scalar(select(LessonProgress).where(LessonProgress.user_id == user.id, LessonProgress.topic_id == topic.id))
    first_open = progress is None
    if first_open:
        progress = LessonProgress(user_id=user.id, topic_id=topic.id, sections_read=[], time_spent_seconds=0, completed=False)
        db.add(progress)
    if body.section and body.section not in progress.sections_read:
        progress.sections_read = [*progress.sections_read, body.section]
    progress.time_spent_seconds += body.seconds
    newly_completed = False
    if body.completed is not None:
        newly_completed = body.completed and not progress.completed
        progress.completed = body.completed
    progress.last_visited = datetime.now(timezone.utc)
    record_activity(db, user.id, seconds=body.seconds, lessons=1 if newly_completed else 0)
    db.flush()
    m = recompute_mastery(db, user.id, topic)
    db.commit()
    return {"sections_read": progress.sections_read, "completed": progress.completed, "mastery": m.level, "score": m.score}


# ───────────── Quizzes ─────────────
@router.get("/topics/{slug}/quiz")
def get_quiz(slug: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    topic = topic_by_slug(db, slug)
    quiz = db.scalar(select(Quiz).where(Quiz.topic_id == topic.id))
    if not quiz:
        raise HTTPException(404, "No quiz for this topic")
    attempts = db.scalars(select(AssessmentAttempt).where(AssessmentAttempt.user_id == user.id, AssessmentAttempt.quiz_id == quiz.id).order_by(AssessmentAttempt.created_at.desc())).all()
    return {
        "title": quiz.title,
        "questions": [{"id": q.id, "kind": q.kind, "prompt": q.prompt, "options": q.options} for q in quiz.questions],
        "attempts": [{"score": a.score, "correct": a.correct, "total": a.total, "created_at": a.created_at.isoformat()} for a in attempts[:10]],
    }


class QuizSubmitIn(BaseModel):
    answers: dict[int, str | int | float | None]


def grade_question(q, given) -> bool:
    if given is None or given == "":
        return False
    try:
        if q.kind == "mcq":
            return int(given) == int(q.answer["index"])
        if q.kind == "numeric":
            value, tol = float(q.answer["value"]), float(q.answer.get("tolerance", 0.01))
            return abs(float(given) - value) <= max(tol, abs(value) * 1e-9)
        text = str(given).lower()
        kws = q.answer.get("keywords", [])
        return bool(kws) and sum(k.lower() in text for k in kws) >= max(1, (len(kws) + 1) // 2)
    except (TypeError, ValueError):
        return False


@router.post("/topics/{slug}/quiz")
def submit_quiz(slug: str, body: QuizSubmitIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    topic = topic_by_slug(db, slug)
    quiz = db.scalar(select(Quiz).where(Quiz.topic_id == topic.id))
    if not quiz:
        raise HTTPException(404, "No quiz for this topic")
    results = []
    correct = 0
    for q in quiz.questions:
        given = body.answers.get(q.id)
        ok = grade_question(q, given)
        correct += ok
        expected = q.options[q.answer["index"]] if q.kind == "mcq" else q.answer.get("value", ", ".join(q.answer.get("keywords", [])))
        results.append({"id": q.id, "prompt": q.prompt, "given": given, "correct": ok, "expected": expected, "explanation": q.explanation})
    total = len(quiz.questions)
    score = correct / total if total else 0
    db.add(AssessmentAttempt(user_id=user.id, quiz_id=quiz.id, score=score, correct=correct, total=total, answers=results))
    record_activity(db, user.id, quizzes=1)
    db.flush()
    m = recompute_mastery(db, user.id, topic)
    db.commit()
    revise = [] if score >= 0.7 else [r["prompt"] for r in results if not r["correct"]]
    return {"score": score, "correct": correct, "total": total, "results": results, "mastery": m.level,
            "mastery_score": m.score, "revise": revise}


# ───────────── Notes & bookmarks ─────────────
class NoteIn(BaseModel):
    content: str = Field(max_length=50_000)


@router.get("/notes")
def list_notes(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    topics = lesson_topics(db)
    notes = db.scalars(select(Note).where(Note.user_id == user.id).order_by(Note.updated_at.desc())).all()
    return [{"topic_slug": n.topic_slug, "title": topics[n.topic_slug].title if n.topic_slug in topics else n.topic_slug,
             "content": n.content, "updated_at": n.updated_at.isoformat()} for n in notes if n.content.strip()]


@router.get("/notes/{slug}")
def get_note(slug: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = db.scalar(select(Note).where(Note.user_id == user.id, Note.topic_slug == slug))
    return {"content": note.content if note else ""}


@router.put("/notes/{slug}")
def put_note(slug: str, body: NoteIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    topic_by_slug(db, slug)
    note = db.scalar(select(Note).where(Note.user_id == user.id, Note.topic_slug == slug))
    if not note:
        note = Note(user_id=user.id, topic_slug=slug)
        db.add(note)
    note.content = body.content
    note.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"ok": True}


class BookmarkIn(BaseModel):
    kind: str = Field(pattern="^(topic|project|challenge|question|resource)$")
    ref_slug: str = Field(max_length=140)
    title: str = Field(max_length=300)


@router.get("/bookmarks")
def list_bookmarks(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Bookmark).where(Bookmark.user_id == user.id).order_by(Bookmark.created_at.desc())).all()
    return [{"kind": b.kind, "ref_slug": b.ref_slug, "title": b.title} for b in rows]


@router.post("/bookmarks")
def toggle_bookmark(body: BookmarkIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    existing = db.scalar(select(Bookmark).where(Bookmark.user_id == user.id, Bookmark.kind == body.kind, Bookmark.ref_slug == body.ref_slug))
    if existing:
        db.delete(existing)
        db.commit()
        return {"bookmarked": False}
    db.add(Bookmark(user_id=user.id, **body.model_dump()))
    db.commit()
    return {"bookmarked": True}
