"""Verify Clerk session tokens and look up the signed-in Clerk user.

Clerk handles the "Sign in with Google" step in the browser. The frontend then sends
the short-lived Clerk session token here; we verify it (RS256 signature against the
instance's JWKS, expiry, and the `azp` origin claim), fetch the user's verified email
from the Clerk Backend API, and the app issues its own session cookie as usual.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import jwt
import requests

from .config import get_settings

CLERK_API = "https://api.clerk.com/v1"
# api.clerk.com answers 403 to urllib's default User-Agent, which PyJWKClient would otherwise send.
USER_AGENT = "learning-portal-backend/1.0"
log = logging.getLogger(__name__)


class ClerkError(Exception):
    """Raised when a Clerk token or user cannot be verified."""


@dataclass
class ClerkIdentity:
    user_id: str
    email: str
    name: str


@lru_cache
def _jwks_client(secret_key: str) -> jwt.PyJWKClient:
    # Clerk serves the instance's public signing keys; the secret key authorises the request.
    return jwt.PyJWKClient(f"{CLERK_API}/jwks", headers={"Authorization": f"Bearer {secret_key}", "User-Agent": USER_AGENT}, cache_keys=True)


def verify_session_token(token: str, allowed_origins: list[str]) -> dict:
    settings = get_settings()
    if not settings.clerk_secret_key:
        raise ClerkError("Clerk is not configured on this server")
    try:
        signing_key = _jwks_client(settings.clerk_secret_key).get_signing_key_from_jwt(token)
        claims = jwt.decode(token, signing_key.key, algorithms=["RS256"], options={"require": ["exp", "iat", "sub"]}, leeway=10)
    except (jwt.PyJWTError, requests.RequestException) as exc:
        log.warning("Clerk token rejected: %s: %s", type(exc).__name__, exc)
        raise ClerkError("Invalid or expired Clerk session") from exc
    azp = claims.get("azp")
    if azp and allowed_origins and azp.rstrip("/") not in {o.rstrip("/") for o in allowed_origins}:
        raise ClerkError("Clerk session was issued for a different site")
    if claims.get("sts") == "pending":
        raise ClerkError("Clerk session is not complete yet")
    return claims


def fetch_identity(user_id: str) -> ClerkIdentity:
    settings = get_settings()
    try:
        r = requests.get(f"{CLERK_API}/users/{user_id}", headers={"Authorization": f"Bearer {settings.clerk_secret_key}"}, timeout=10)
    except requests.RequestException as exc:
        raise ClerkError("Could not reach Clerk") from exc
    if r.status_code != 200:
        raise ClerkError("Could not load the Clerk user")
    data = r.json()
    primary_id = data.get("primary_email_address_id")
    emails = data.get("email_addresses") or []
    primary = next((e for e in emails if e.get("id") == primary_id), emails[0] if emails else None)
    if not primary or (primary.get("verification") or {}).get("status") != "verified":
        raise ClerkError("Your Google account email is not verified")
    email = primary["email_address"].lower()
    name = " ".join(p for p in [data.get("first_name"), data.get("last_name")] if p) or email.split("@")[0]
    return ClerkIdentity(user_id=data["id"], email=email, name=name)
