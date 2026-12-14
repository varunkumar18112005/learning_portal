"""Coding Lab.

User code is executed in the learner's browser inside a WebAssembly sandbox (Pyodide
for Python, sql.js for SQL) running in a Web Worker with a hard timeout. It is never
executed on this server. The server stores challenges and submission results.
"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import CodingChallenge, CodingSubmission, Topic, User
from ..security import get_current_user
from ..services.progress import record_activity, recompute_mastery
from ..tracks import in_tracks, resolve_track

router = APIRouter(prefix="/api/challenges", tags=["coding"])
DIFF_ORDER = {"easy": 0, "medium": 1, "hard": 2}


@router.get("")
def list_challenges(track: str | None = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    solved = set(db.scalars(select(CodingSubmission.challenge_id).where(CodingSubmission.user_id == user.id, CodingSubmission.status == "accepted")))
    attempted = set(db.scalars(select(CodingSubmission.challenge_id).where(CodingSubmission.user_id == user.id)))
    rows = db.scalars(select(CodingChallenge)).all()
    if track != "all":
        t = resolve_track(user, track)
        rows = [c for c in rows if in_tracks(c.data.get("tracks"), t)]
    rows = sorted(rows, key=lambda c: (c.category, DIFF_ORDER.get(c.difficulty, 9), c.title))
    return [{
        "slug": c.slug, "title": c.title, "category": c.category, "difficulty": c.difficulty, "language": c.language,
        "tags": c.data.get("tags", []), "status": "solved" if c.id in solved else ("attempted" if c.id in attempted else "new"),
    } for c in rows]


@router.get("/{slug}")
def get_challenge(slug: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = db.scalar(select(CodingChallenge).where(CodingChallenge.slug == slug))
    if not c:
        raise HTTPException(404, "Challenge not found")
    subs = db.scalars(select(CodingSubmission).where(CodingSubmission.user_id == user.id, CodingSubmission.challenge_id == c.id).order_by(CodingSubmission.created_at.desc())).all()
    return {
        "slug": c.slug, "title": c.title, "category": c.category, "difficulty": c.difficulty, "language": c.language,
        "topic": c.topic_slug, **{k: v for k, v in c.data.items() if k not in ("slug", "title", "category", "difficulty", "language", "topic")},
        "submissions": [{"passed": s.passed, "total": s.total, "status": s.status, "created_at": s.created_at.isoformat(), "code": s.code} for s in subs[:20]],
    }


class SubmissionIn(BaseModel):
    code: str = Field(max_length=100_000)
    passed: int = Field(ge=0)
    total: int = Field(ge=1)
    status: str = Field(pattern="^(accepted|failed|error|timeout)$")


@router.post("/{slug}/submissions")
def submit(slug: str, body: SubmissionIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = db.scalar(select(CodingChallenge).where(CodingChallenge.slug == slug))
    if not c:
        raise HTTPException(404, "Challenge not found")
    status = "accepted" if body.status == "accepted" and body.passed == body.total else ("failed" if body.status == "accepted" else body.status)
    already = db.scalar(select(func.count()).select_from(CodingSubmission).where(CodingSubmission.user_id == user.id, CodingSubmission.challenge_id == c.id, CodingSubmission.status == "accepted"))
    db.add(CodingSubmission(user_id=user.id, challenge_id=c.id, code=body.code, passed=body.passed, total=body.total, status=status))
    record_activity(db, user.id, problems=1 if status == "accepted" and not already else 0)
    db.flush()
    if c.topic_slug:
        topic = db.scalar(select(Topic).where(Topic.slug == c.topic_slug))
        if topic:
            recompute_mastery(db, user.id, topic)
    db.commit()
    return {"status": status}
