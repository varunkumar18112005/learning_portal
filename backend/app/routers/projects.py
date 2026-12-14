from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Project, ProjectMilestone, User, UserMilestone
from ..security import get_current_user
from ..services.progress import record_activity
from ..tracks import in_tracks, resolve_track

router = APIRouter(prefix="/api/projects", tags=["projects"])
TIERS = ["beginner", "intermediate", "advanced", "industry", "research"]


def _done_ids(db: Session, user_id: int) -> dict[int, UserMilestone]:
    return {m.milestone_id: m for m in db.scalars(select(UserMilestone).where(UserMilestone.user_id == user_id))}


@router.get("")
def list_projects(track: str | None = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    done = _done_ids(db, user.id)
    projects = db.scalars(select(Project)).all()
    if track != "all":
        t = resolve_track(user, track)
        projects = [p for p in projects if in_tracks(p.data.get("tracks"), t)]
    out = []
    for p in sorted(projects, key=lambda p: (TIERS.index(p.tier) if p.tier in TIERS else 99, p.title)):
        total = len(p.milestones)
        completed = sum(1 for m in p.milestones if m.id in done)
        out.append({
            "slug": p.slug, "title": p.title, "tier": p.tier, "summary": p.summary,
            "stack": p.data.get("stack", []), "duration": p.data.get("duration"), "tracks": p.data.get("tracks", ["ai-engineer"]),
            "milestones_total": total, "milestones_done": completed,
        })
    return out


@router.get("/{slug}")
def get_project(slug: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    p = db.scalar(select(Project).where(Project.slug == slug))
    if not p:
        raise HTTPException(404, "Project not found")
    done = _done_ids(db, user.id)
    return {
        "slug": p.slug, "title": p.title, "tier": p.tier, "summary": p.summary, "data": p.data,
        "milestones": [{
            "key": m.key, "title": m.title, "description": m.description, "checkpoints": m.checkpoints,
            "completed": m.id in done, "notes": done[m.id].notes if m.id in done else "",
            "completed_at": done[m.id].completed_at.isoformat() if m.id in done else None,
        } for m in p.milestones],
    }


class MilestoneIn(BaseModel):
    completed: bool
    notes: str = Field(default="", max_length=10_000)


@router.post("/{slug}/milestones/{key}")
def set_milestone(slug: str, key: str, body: MilestoneIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    p = db.scalar(select(Project).where(Project.slug == slug))
    ms = db.scalar(select(ProjectMilestone).where(ProjectMilestone.project_id == p.id, ProjectMilestone.key == key)) if p else None
    if not ms:
        raise HTTPException(404, "Milestone not found")
    row = db.scalar(select(UserMilestone).where(UserMilestone.user_id == user.id, UserMilestone.milestone_id == ms.id))
    if body.completed:
        if not row:
            db.add(UserMilestone(user_id=user.id, milestone_id=ms.id, notes=body.notes))
            record_activity(db, user.id, problems=0)
        else:
            row.notes = body.notes
    elif row:
        db.delete(row)
    db.commit()
    return {"ok": True}
