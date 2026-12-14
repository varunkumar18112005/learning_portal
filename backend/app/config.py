"""Application settings loaded from environment variables / .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    app_name: str = "AI Engineer Mastery Hub"
    environment: str = "development"

    # PostgreSQL in production, e.g. postgresql+psycopg://user:pass@localhost:5432/aihub
    # Falls back to a local SQLite file so the app runs without a database server.
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'app.db').as_posix()}"

    jwt_secret: str = "change-me-in-production-please-use-a-long-random-string"
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 60 * 24 * 7
    cookie_secure: bool = False

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Google sign-in (optional). OAuth client ID from Google Cloud Console.
    google_client_id: str | None = None

    # Clerk ("Continue with Google"). The publishable key is public; the secret key stays on the server.
    # Also accept the names Clerk's Next.js / Vite snippets use, so a key pasted from the dashboard just works.
    clerk_publishable_key: str | None = Field(default=None, validation_alias=AliasChoices(
        "CLERK_PUBLISHABLE_KEY", "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY", "VITE_CLERK_PUBLISHABLE_KEY"))
    clerk_secret_key: str | None = None

    content_dir: Path = BASE_DIR / "content"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
