from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db
from ..models import User, UserProfile
from ..security import COOKIE_NAME, create_access_token, get_current_user
from ..tracks import normalize_role, user_track

router = APIRouter(prefix="/api/auth", tags=["auth"])
settings = get_settings()


class ClerkIn(BaseModel):
    token: str = Field(min_length=20, max_length=8192)


class ProfileIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    skill_level: str | None = Field(default=None, pattern="^(beginner|intermediate|advanced|research)$")
    target_role: str | None = Field(default=None, pattern="^(ai_engineer|ml_engineer|genai_engineer|data_scientist|applied_scientist|data_analyst)$")
    schedule_months: int | None = Field(default=None, ge=3, le=12)
    weekly_goal_hours: float | None = Field(default=None, ge=1, le=80)
    preferred_difficulty: str | None = Field(default=None, pattern="^(beginner|intermediate|advanced|research)$")
    start_date: date | None = None
    theme: str | None = Field(default=None, pattern="^(dark|light)$")


def user_out(user: User) -> dict:
    p = user.profile
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "role": user.role,
        "profile": {
            "skill_level": p.skill_level,
            "target_role": normalize_role(p.target_role),
            "track": user_track(user),
            "needs_goal": not p.target_role,  # new account that has not picked a goal yet
            "schedule_months": p.schedule_months,
            "weekly_goal_hours": p.weekly_goal_hours,
            "start_date": p.start_date.isoformat(),
            "preferred_difficulty": p.preferred_difficulty,
            "theme": p.theme,
        },
    }


def _set_cookie(response: Response, user: User) -> None:
    response.set_cookie(
        COOKIE_NAME,
        create_access_token(user.id),
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=settings.access_token_minutes * 60,
        path="/",
    )


def _create_user(db: Session, email: str, name: str, target_role: str = "") -> User:
    """`target_role` stays empty for new accounts, so the app asks for a goal on the first visit."""
    user = User(email=email.lower(), name=name)
    user.profile = UserProfile(start_date=date.today(), target_role=target_role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.get("/config")
def public_config():
    """Feature flags the frontend needs before login. Contains no secrets."""
    clerk_on = bool(settings.clerk_publishable_key and settings.clerk_secret_key)
    return {"clerk_publishable_key": settings.clerk_publishable_key if clerk_on else None}


@router.post("/clerk")
def clerk_login(body: ClerkIn, request: Request, response: Response, db: Session = Depends(get_db)):
    """Exchange a Clerk session token for the app's own session."""
    from ..clerk_auth import ClerkError, fetch_identity, verify_session_token

    if not (settings.clerk_publishable_key and settings.clerk_secret_key):
        raise HTTPException(501, "Sign-in is not configured on this server (set the Clerk keys)")
    own_origin = f"{request.url.scheme}://{request.url.netloc}"
    try:
        claims = verify_session_token(body.token, settings.cors_origin_list + [own_origin])
        identity = fetch_identity(claims["sub"])
    except ClerkError as exc:
        raise HTTPException(401, str(exc)) from exc
    user = db.scalar(select(User).where(User.email == identity.email))
    if user is None:
        user = _create_user(db, identity.email, identity.name)
    _set_cookie(response, user)
    return user_out(user)


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return user_out(user)


@router.patch("/me")
def update_me(body: ProfileIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    data = body.model_dump(exclude_none=True)
    if "name" in data:
        user.name = data.pop("name").strip()
    for k, v in data.items():
        setattr(user.profile, k, v)
    db.commit()
    db.refresh(user)
    return user_out(user)
