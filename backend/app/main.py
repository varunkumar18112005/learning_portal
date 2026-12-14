"""FastAPI application entry point."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .content_loader import load_all_content
from .database import Base, SessionLocal, engine
from .routers import auth, coding, curriculum, insights, interview, projects

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
settings = get_settings()


def _add_missing_columns() -> None:
    """create_all never alters existing tables; add columns introduced after a database was created."""
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    if "modules" in insp.get_table_names() and "track" not in {c["name"] for c in insp.get_columns("modules")}:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE modules ADD COLUMN track VARCHAR(40) DEFAULT 'ai-engineer'"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.environment == "production" and (settings.jwt_secret.startswith("change-me") or len(settings.jwt_secret) < 32):
        raise RuntimeError("Set JWT_SECRET to a long random value (32+ characters) before running in production.")
    Base.metadata.create_all(bind=engine)
    _add_missing_columns()
    with SessionLocal() as db:
        load_all_content(db)
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for r in (auth, curriculum, projects, coding, interview, insights):
    app.include_router(r.router)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    logging.getLogger("app").exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Serve the built frontend (frontend/dist) in production from the same origin.
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        candidate = DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")
