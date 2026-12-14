"""Test fixtures: an isolated SQLite database with all content loaded."""
import os
import tempfile
from pathlib import Path

import pytest

_tmp = Path(tempfile.mkdtemp(prefix="aihub-test-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["GOOGLE_CLIENT_ID"] = ""
os.environ["CLERK_PUBLISHABLE_KEY"] = ""   # never use a developer's real Clerk keys from backend/.env
os.environ["CLERK_SECRET_KEY"] = ""
os.environ["NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY"] = ""
os.environ["VITE_CLERK_PUBLISHABLE_KEY"] = ""
os.environ["ENVIRONMENT"] = "test"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def _app():
    with TestClient(app) as c:   # runs lifespan → creates tables and loads content
        yield app


def _client(app_, email: str) -> TestClient:
    c = TestClient(app_)
    r = c.post("/api/auth/register", json={"email": email, "password": "correct-horse-1", "name": "Test User"})
    assert r.status_code == 201, r.text
    return c


@pytest.fixture
def client(_app, request):
    return _client(_app, f"user-{request.node.name.lower()}@example.com")


@pytest.fixture
def make_client(_app):
    return lambda email: _client(_app, email)


@pytest.fixture
def anon(_app):
    return TestClient(_app)
