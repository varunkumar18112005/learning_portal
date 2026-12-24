"""Learning tracks (career paths).

Each module in curriculum.yaml belongs to one track; roadmap phases, projects and
coding challenges declare the tracks they serve. A learner's track follows the
target role chosen in their profile.
"""
from __future__ import annotations

TRACKS: dict[str, dict] = {
    "ai-engineer": {
        "title": "AI Engineer",
        "description": "Programming, maths, machine learning, deep learning, NLP, generative AI, computer vision and MLOps.",
    },
    "data-analyst": {
        "title": "Data Analyst",
        "description": "Spreadsheets, SQL, statistics, Python for analysis, visualisation, BI tools and business analytics.",
    },
}
DEFAULT_TRACK = "ai-engineer"

# Target roles offered in the UI and the track each one follows.
ROLE_TRACK = {
    "ai_engineer": "ai-engineer", "ml_engineer": "ai-engineer", "genai_engineer": "ai-engineer",
    "data_scientist": "ai-engineer", "applied_scientist": "ai-engineer", "data_analyst": "data-analyst",
}


def normalize_role(role: str | None) -> str:
    """Map stored/legacy values ("AI Engineer", "data-analyst") to a role key; unknown values become ai_engineer."""
    key = (role or "").strip().lower().replace(" ", "_").replace("-", "_")
    return key if key in ROLE_TRACK else "ai_engineer"


def track_for_role(role: str | None) -> str:
    key = (role or "").strip().lower().replace(" ", "_").replace("-", "_")
    return ROLE_TRACK.get(key, DEFAULT_TRACK)


def user_track(user) -> str:
    return track_for_role(user.profile.target_role if user.profile else None)


def resolve_track(user, requested: str | None) -> str:
    """`requested` may name a track explicitly (browsing another path); otherwise use the learner's own."""
    return requested if requested in TRACKS else user_track(user)


def in_tracks(declared: list | None, track: str) -> bool:
    """Content without a `tracks` list belongs to the AI Engineer track (the original catalogue)."""
    return track in (declared or [DEFAULT_TRACK])


# Interview question and resource categories relevant to each track.
INTERVIEW_CATEGORIES = {
    "ai-engineer": {"python", "math", "ml", "dl", "genai", "mlops", "system_design", "behavioral"},
    "data-analyst": {"sql_analytics", "statistics", "analytics", "bi_viz", "behavioral"},
}
RESOURCE_CATEGORIES = {
    "ai-engineer": {"Python", "Mathematics", "Data", "Machine Learning", "Deep Learning", "NLP & GenAI", "Computer Vision", "MLOps", "Interview Prep"},
    "data-analyst": {"Python", "Data", "Data Analytics", "BI & Visualization"},
}


def counts_as_lesson(entry, target) -> bool:
    """Whether curriculum entry `entry` contributes lesson `target` to its module.

    Aliases inside the same track are cross-listings of a lesson counted elsewhere in
    that track, so they are skipped; aliases pointing into another track are how a track
    reuses an existing lesson (e.g. Data Analyst → SQL), so they count.
    """
    if target is None or not target.has_lesson:
        return False
    return not entry.alias_of or target.module.track != entry.module.track


def track_lesson_topics(db, track: str) -> list:
    """Canonical lesson topics of a track, in curriculum order, without duplicates."""
    from sqlalchemy import select

    from .models import Module, Topic

    by_slug = {t.slug: t for t in db.scalars(select(Topic))}
    out, seen = [], set()
    for m in db.scalars(select(Module).where(Module.track == track).order_by(Module.order)):
        for t in m.topics:
            target = by_slug.get(t.alias_of) if t.alias_of else t
            if counts_as_lesson(t, target) and target.id not in seen:
                seen.add(target.id)
                out.append(target)
    return out
