"""Test fixtures: an isolated SQLite database with all content loaded."""
import os
import tempfile
from pathlib import Path

import pytest

_tmp = Path(tempfile.mkdtemp(prefix="aihub-test-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["CLERK_PUBLISHABLE_KEY"] = ""   # never use a developer's real Clerk keys from backend/.env
os.environ["CLERK_SECRET_KEY"] = ""
os.environ["NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY"] = ""
os.environ["VITE_CLERK_PUBLISHABLE_KEY"] = ""
os.environ["ENVIRONMENT"] = "test"

from fastapi.testclient import TestClient  # noqa: E402

from app.database import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.routers.auth import _create_user  # noqa: E402
from app.security import create_access_token  # noqa: E402


@pytest.fixture(scope="session")
def _app():
    with TestClient(app) as c:   # runs lifespan → creates tables and loads content
        yield app


def _client(app_, email: str) -> TestClient:
    """A signed-in client. The Clerk exchange itself is covered in test_clerk.py."""
    with SessionLocal() as db:
        token = create_access_token(_create_user(db, email, "Test User", target_role="ai_engineer").id)
    return TestClient(app_, headers={"Authorization": f"Bearer {token}"})


@pytest.fixture
def client(_app, request):
    return _client(_app, f"user-{request.node.name.lower()}@example.com")


@pytest.fixture
def make_client(_app):
    return lambda email: _client(_app, email)


@pytest.fixture
def anon(_app):
    return TestClient(_app)
