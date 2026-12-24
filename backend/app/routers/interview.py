import random
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import InterviewQuestion, MockInterviewSession, User
from ..security import get_current_user
from ..services.evaluator import evaluate, parse_key_point
from ..services.progress import record_activity
from ..tracks import INTERVIEW_CATEGORIES, user_track

router = APIRouter(prefix="/api/interview", tags=["interview"])

CATEGORIES = {
    "python": "Python",
    "math": "Mathematics",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "genai": "NLP & Generative AI",
    "mlops": "MLOps",
    "system_design": "AI System Design",
    "behavioral": "HR & Behavioral",
    "sql_analytics": "SQL for Analytics",
    "statistics": "Statistics & Experimentation",
    "analytics": "Business Analytics & Cases",
    "bi_viz": "Visualisation & BI Tools",
}

MODES = {
    "fresher": {"title": "Fresher AI Engineer", "categories": ["python", "math", "ml", "behavioral"], "difficulties": ["beginner", "intermediate"]},
    "junior_ml": {"title": "Junior ML Engineer", "categories": ["python", "ml", "dl", "mlops"], "difficulties": ["beginner", "intermediate"]},
    "ai_engineer": {"title": "AI Engineer", "categories": ["ml", "dl", "genai", "mlops", "system_design"], "difficulties": ["intermediate", "advanced"]},
    "genai_engineer": {"title": "Generative AI Engineer", "categories": ["genai", "dl", "system_design", "mlops"], "difficulties": ["intermediate", "advanced"]},
    "ml_engineer": {"title": "ML Engineer", "categories": ["ml", "mlops", "system_design", "python"], "difficulties": ["intermediate", "advanced"]},
    "applied_scientist": {"title": "Applied Scientist", "categories": ["math", "ml", "dl", "genai"], "difficulties": ["intermediate", "advanced"]},
    "junior_analyst": {"title": "Junior Data Analyst", "categories": ["sql_analytics", "statistics", "bi_viz", "behavioral"], "difficulties": ["beginner", "intermediate"]},
    "data_analyst": {"title": "Data Analyst", "categories": ["sql_analytics", "statistics", "analytics", "bi_viz"], "difficulties": ["intermediate", "advanced"]},
}


def q_out(q: InterviewQuestion, include_answer: bool = True) -> dict:
    data = {
        "id": q.id, "slug": q.slug, "category": q.category, "category_title": CATEGORIES.get(q.category, q.category),
        "subcategory": q.subcategory, "difficulty": q.difficulty, "kind": q.kind, "question": q.question,
        "related_topic": q.related_topic, "roles": q.roles,
    }
    if include_answer:
        data["answer"] = q.answer
        data["key_points"] = [parse_key_point(k)[0] for k in q.key_points]
        data["details"] = q.details
    return data


@router.get("/meta")
def meta(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    allowed = INTERVIEW_CATEGORIES[user_track(user)]
    counts: dict[str, int] = {}
    for c in db.scalars(select(InterviewQuestion.category)):
        counts[c] = counts.get(c, 0) + 1
    return {
        "categories": [{"key": k, "title": v, "count": counts.get(k, 0)} for k, v in CATEGORIES.items() if k in allowed],
        "modes": [{"key": k, **v} for k, v in MODES.items() if set(v["categories"]) <= allowed],
    }


@router.get("/questions")
def list_questions(category: str | None = None, difficulty: str | None = None, kind: str | None = None,
                   user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    stmt = select(InterviewQuestion)
    if category:
        stmt = stmt.where(InterviewQuestion.category == category)
    else:
        stmt = stmt.where(InterviewQuestion.category.in_(INTERVIEW_CATEGORIES[user_track(user)]))
    if difficulty:
        stmt = stmt.where(InterviewQuestion.difficulty == difficulty)
    if kind:
        stmt = stmt.where(InterviewQuestion.kind == kind)
    return [q_out(q) for q in db.scalars(stmt.order_by(InterviewQuestion.category, InterviewQuestion.subcategory, InterviewQuestion.id))]


@router.get("/questions/{slug}")
def get_question(slug: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.scalar(select(InterviewQuestion).where(InterviewQuestion.slug == slug))
    if not q:
        raise HTTPException(404, "Question not found")
    return q_out(q)


class AnswerIn(BaseModel):
    answer: str = Field(max_length=20_000)


@router.post("/questions/{slug}/evaluate")
async def evaluate_practice(slug: str, body: AnswerIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.scalar(select(InterviewQuestion).where(InterviewQuestion.slug == slug))
    if not q:
        raise HTTPException(404, "Question not found")
    result = await evaluate(q, body.answer)
    record_activity(db, user.id, quizzes=1)
    db.commit()
    return result


class SessionIn(BaseModel):
    mode: str
    category: str = "mixed"
    difficulty: str = "mixed"
    count: int = Field(default=5, ge=1, le=20)
    timed: bool = False
    seconds_per_question: int = Field(default=180, ge=30, le=1800)


def session_out(s: MockInterviewSession, db: Session) -> dict:
    qs = {q.id: q for q in db.scalars(select(InterviewQuestion).where(InterviewQuestion.id.in_(s.question_ids)))}
    answered = {r["question_id"]: r for r in s.responses}
    finished = s.status == "finished"
    return {
        "id": s.id, "mode": s.mode, "mode_title": MODES.get(s.mode, {}).get("title", s.mode), "category": s.category,
        "difficulty": s.difficulty, "time_limit_seconds": s.time_limit_seconds, "status": s.status,
        "overall_score": s.overall_score, "started_at": s.started_at.isoformat(),
        "finished_at": s.finished_at.isoformat() if s.finished_at else None,
        "questions": [{**q_out(qs[qid], include_answer=finished), "response": answered.get(qid)} for qid in s.question_ids if qid in qs],
    }


@router.post("/sessions", status_code=201)
def start_session(body: SessionIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if body.mode not in MODES:
        raise HTTPException(400, "Unknown interview mode")
    mode = MODES[body.mode]
    cats = mode["categories"] if body.category == "mixed" else [body.category]
    diffs = mode["difficulties"] if body.difficulty == "mixed" else [body.difficulty]
    pool = list(db.scalars(select(InterviewQuestion).where(InterviewQuestion.category.in_(cats), InterviewQuestion.difficulty.in_(diffs))))
    if len(pool) < body.count:  # widen difficulty before giving up
        pool = list(db.scalars(select(InterviewQuestion).where(InterviewQuestion.category.in_(cats))))
    if not pool:
        raise HTTPException(400, "No questions match these settings")
    # Spread questions across categories round-robin for a realistic loop.
    random.shuffle(pool)
    by_cat: dict[str, list] = {}
    for q in pool:
        by_cat.setdefault(q.category, []).append(q)
    picked = []
    while len(picked) < min(body.count, len(pool)):
        for c in list(by_cat):
            if by_cat[c] and len(picked) < body.count:
                picked.append(by_cat[c].pop())
    s = MockInterviewSession(
        user_id=user.id, mode=body.mode, category=body.category, difficulty=body.difficulty,
        time_limit_seconds=body.seconds_per_question * len(picked) if body.timed else None,
        question_ids=[q.id for q in picked], responses=[],
    )
    db.add(s)
    db.commit()
    return session_out(s, db)


@router.get("/sessions")
def list_sessions(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(MockInterviewSession).where(MockInterviewSession.user_id == user.id).order_by(MockInterviewSession.started_at.desc())).all()
    return [{"id": s.id, "mode_title": MODES.get(s.mode, {}).get("title", s.mode), "status": s.status, "overall_score": s.overall_score,
             "questions": len(s.question_ids), "answered": len(s.responses), "started_at": s.started_at.isoformat()} for s in rows]


def _own_session(db: Session, user: User, session_id: int) -> MockInterviewSession:
    s = db.get(MockInterviewSession, session_id)
    if not s or s.user_id != user.id:
        raise HTTPException(404, "Session not found")
    return s


@router.get("/sessions/{session_id}")
def get_session(session_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return session_out(_own_session(db, user, session_id), db)


class SessionAnswerIn(BaseModel):
    question_id: int
    answer: str = Field(max_length=20_000)
    seconds: int = Field(default=0, ge=0, le=7200)


@router.post("/sessions/{session_id}/answer")
async def answer_session(session_id: int, body: SessionAnswerIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = _own_session(db, user, session_id)
    if s.status != "in_progress":
        raise HTTPException(400, "Session already finished")
    if body.question_id not in s.question_ids:
        raise HTTPException(400, "Question is not part of this session")
    q = db.get(InterviewQuestion, body.question_id)
    result = await evaluate(q, body.answer)
    responses = [r for r in s.responses if r["question_id"] != body.question_id]
    responses.append({"question_id": body.question_id, "answer": body.answer, "seconds": body.seconds, "evaluation": result})
    s.responses = responses
    record_activity(db, user.id, seconds=body.seconds)
    db.commit()
    return result


@router.post("/sessions/{session_id}/finish")
def finish_session(session_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = _own_session(db, user, session_id)
    if s.status != "finished":
        scores = {r["question_id"]: r["evaluation"]["score"] for r in s.responses}
        s.overall_score = round(sum(scores.get(qid, 0) for qid in s.question_ids) / len(s.question_ids) * 10, 1)
        s.status = "finished"
        s.finished_at = datetime.now(timezone.utc)
        record_activity(db, user.id, quizzes=1)
        db.commit()
    out = session_out(s, db)
    # Weakness analysis: categories / subcategories with low scores, plus missing concepts.
    weak: dict[str, list[float]] = {}
    missing: list[str] = []
    for q in out["questions"]:
        r = q.get("response")
        score = r["evaluation"]["score"] if r else 0
        weak.setdefault(f'{q["category_title"]} · {q["subcategory"]}', []).append(score)
        if r:
            missing += r["evaluation"].get("missing", [])[:3]
        else:
            missing.append(f'Unanswered: {q["question"][:80]}')
    out["analysis"] = {
        "by_area": sorted([{"area": k, "score": round(sum(v) / len(v), 1)} for k, v in weak.items()], key=lambda x: x["score"]),
        "missing_concepts": missing[:12],
    }
    return out
