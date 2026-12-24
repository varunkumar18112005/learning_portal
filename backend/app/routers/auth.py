from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db
from ..models import User, UserProfile
from ..security import COOKIE_NAME, create_access_token, get_current_user, hash_password, verify_password

from ..tracks import normalize_role, user_track

router = APIRouter(prefix="/api/auth", tags=["auth"])
settings = get_settings()


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=1, max_length=120)
    target_role: str | None = Field(default=None, pattern="^(ai_engineer|ml_engineer|genai_engineer|data_scientist|applied_scientist|data_analyst)$")


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class GoogleIn(BaseModel):
    credential: str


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
            "needs_goal": not p.target_role,  # signed up with Google and has not picked a goal yet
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


def _create_user(db: Session, email: str, name: str, password_hash: str | None = None, google_sub: str | None = None,
                 target_role: str | None = None) -> User:
    user = User(email=email.lower(), name=name, password_hash=password_hash, google_sub=google_sub)
    user.profile = UserProfile(start_date=date.today(), target_role="ai_engineer" if target_role is None else target_role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.get("/config")
def public_config():
    """Feature flags the frontend needs before login. Contains no secrets."""
    clerk_on = bool(settings.clerk_publishable_key and settings.clerk_secret_key)
    return {"google_client_id": settings.google_client_id,
            "clerk_publishable_key": settings.clerk_publishable_key if clerk_on else None}


@router.post("/register", status_code=201)
def register(body: RegisterIn, response: Response, db: Session = Depends(get_db)):
    if db.scalar(select(User).where(User.email == body.email.lower())):
        raise HTTPException(409, "An account with this email already exists")
    user = _create_user(db, body.email, body.name.strip(), password_hash=hash_password(body.password), target_role=body.target_role)
    _set_cookie(response, user)
    return user_out(user)


@router.post("/login")
def login(body: LoginIn, response: Response, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    _set_cookie(response, user)
    return user_out(user)


@router.post("/google")
def google_login(body: GoogleIn, response: Response, db: Session = Depends(get_db)):
    if not settings.google_client_id:
        raise HTTPException(501, "Google sign-in is not configured on this server (set GOOGLE_CLIENT_ID)")
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    try:
        info = id_token.verify_oauth2_token(body.credential, google_requests.Request(), settings.google_client_id)
    except ValueError as exc:
        raise HTTPException(401, "Invalid Google credential") from exc
    if not info.get("email_verified"):
        raise HTTPException(401, "Google account email is not verified")
    user = db.scalar(select(User).where(User.google_sub == info["sub"]))
    if user is None:
        user = db.scalar(select(User).where(User.email == info["email"].lower()))
        if user:
            user.google_sub = info["sub"]
            db.commit()
        else:
            user = _create_user(db, info["email"], info.get("name") or info["email"].split("@")[0], google_sub=info["sub"], target_role="")
    _set_cookie(response, user)
    return user_out(user)


@router.post("/clerk")
def clerk_login(body: ClerkIn, request: Request, response: Response, db: Session = Depends(get_db)):
    """Exchange a Clerk session token (after "Continue with Google") for the app's own session."""
    from ..clerk_auth import ClerkError, fetch_identity, verify_session_token

    if not (settings.clerk_publishable_key and settings.clerk_secret_key):
        raise HTTPException(501, "Google sign-in via Clerk is not configured on this server")
    own_origin = f"{request.url.scheme}://{request.url.netloc}"
    try:
        claims = verify_session_token(body.token, settings.cors_origin_list + [own_origin])
        identity = fetch_identity(claims["sub"])
    except ClerkError as exc:
        raise HTTPException(401, str(exc)) from exc
    user = db.scalar(select(User).where(User.email == identity.email))
    if user is None:
        user = _create_user(db, identity.email, identity.name, target_role="")  # asked on first visit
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
