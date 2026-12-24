"""Clerk sign-in exchange: real RS256 tokens, Clerk network calls stubbed."""
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app import clerk_auth
from app.config import get_settings

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
ORIGIN = "http://testserver"


class _Key:
    key = KEY.public_key()


class _JWKS:
    def get_signing_key_from_jwt(self, token):
        return _Key()


def make_token(sub="user_abc", azp=ORIGIN, exp_in=60, key=KEY):
    now = int(time.time())
    return jwt.encode({"sub": sub, "azp": azp, "iat": now, "nbf": now, "exp": now + exp_in, "sid": "sess_1"}, key, algorithm="RS256")


class _Resp:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


def clerk_user(email, verified=True):
    return {"id": "user_abc", "first_name": "Ada", "last_name": "Lovelace", "primary_email_address_id": "em_1",
            "email_addresses": [{"id": "em_1", "email_address": email, "verification": {"status": "verified" if verified else "unverified"}}]}


@pytest.fixture
def clerk_on(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "clerk_publishable_key", "pk_test_example")
    monkeypatch.setattr(s, "clerk_secret_key", "sk_test_example")
    monkeypatch.setattr(clerk_auth, "_jwks_client", lambda secret: _JWKS())
    users = {}
    monkeypatch.setattr(clerk_auth.requests, "get", lambda url, headers, timeout: _Resp(200, users["current"]))
    return users


def test_config_hides_clerk_until_fully_configured(_app, monkeypatch):
    c = TestClient(_app)
    assert c.get("/api/auth/config").json()["clerk_publishable_key"] is None
    monkeypatch.setattr(get_settings(), "clerk_publishable_key", "pk_test_example")
    assert c.get("/api/auth/config").json()["clerk_publishable_key"] is None      # secret key still missing
    assert c.post("/api/auth/clerk", json={"token": make_token()}).status_code == 501


def test_clerk_creates_account_and_session(_app, clerk_on):
    clerk_on["current"] = clerk_user("Ada.Clerk@Example.com")
    c = TestClient(_app)
    assert c.get("/api/auth/config").json()["clerk_publishable_key"] == "pk_test_example"
    r = c.post("/api/auth/clerk", json={"token": make_token()})
    assert r.status_code == 200, r.text
    assert r.json()["email"] == "ada.clerk@example.com" and r.json()["name"] == "Ada Lovelace"
    assert c.get("/api/auth/me").status_code == 200          # the app's own cookie was set
    c.post("/api/auth/logout")
    assert c.get("/api/auth/me").status_code == 401


def test_existing_email_account_is_reused(_app, make_client, clerk_on):
    existing = make_client("linked@example.com")
    before = existing.get("/api/auth/me").json()["id"]
    clerk_on["current"] = clerk_user("linked@example.com")
    r = TestClient(_app).post("/api/auth/clerk", json={"token": make_token()})
    assert r.status_code == 200 and r.json()["id"] == before


@pytest.mark.parametrize("token_kwargs", [
    {"exp_in": -120},                                        # expired
    {"azp": "https://evil.example"},                         # issued for another site
    {"key": rsa.generate_private_key(public_exponent=65537, key_size=2048)},   # wrong signature
])
def test_bad_tokens_rejected(_app, clerk_on, token_kwargs):
    clerk_on["current"] = clerk_user("bad@example.com")
    r = TestClient(_app).post("/api/auth/clerk", json={"token": make_token(**token_kwargs)})
    assert r.status_code == 401


def test_unverified_email_rejected(_app, clerk_on):
    clerk_on["current"] = clerk_user("unverified@example.com", verified=False)
    assert TestClient(_app).post("/api/auth/clerk", json={"token": make_token()}).status_code == 401


def test_publishable_key_accepts_framework_names(monkeypatch):
    from app.config import Settings
    for name in ["CLERK_PUBLISHABLE_KEY", "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY", "VITE_CLERK_PUBLISHABLE_KEY"]:
        for other in ["CLERK_PUBLISHABLE_KEY", "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY", "VITE_CLERK_PUBLISHABLE_KEY"]:
            monkeypatch.delenv(other, raising=False)
        monkeypatch.setenv(name, "pk_test_alias")
        assert Settings(_env_file=None).clerk_publishable_key == "pk_test_alias"


def test_jwks_request_does_not_use_urllib_user_agent():
    """api.clerk.com returns 403 to "Python-urllib/x.y", which broke every real sign-in."""
    from app import clerk_auth
    clerk_auth._jwks_client.cache_clear()
    client = clerk_auth._jwks_client("sk_test_example")
    assert client.headers["User-Agent"] == clerk_auth.USER_AGENT
    clerk_auth._jwks_client.cache_clear()


def test_new_user_is_asked_for_a_goal_once(_app, clerk_on):
    clerk_on["current"] = clerk_user("goal@example.com")
    c = TestClient(_app)
    assert c.post("/api/auth/clerk", json={"token": make_token()}).json()["profile"]["needs_goal"] is True
    profile = c.patch("/api/auth/me", json={"target_role": "data_analyst"}).json()["profile"]
    assert profile["needs_goal"] is False and profile["track"] == "data-analyst"
