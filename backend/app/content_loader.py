"""Loads version-controlled curriculum content from /content into the database.

Content is idempotently upserted by slug on every startup, so editing a Markdown or
YAML file and restarting the server is all that is needed to publish new material.
User data (progress, attempts, notes …) is never touched by the loader.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import get_settings
from .models import (
    CodingChallenge,
    InterviewQuestion,
    LearningPath,
    Lesson,
    Module,
    Project,
    ProjectMilestone,
    Question,
    Quiz,
    Resource,
    Topic,
)

log = logging.getLogger(__name__)
SECTION_RE = re.compile(r"^## \[(?P<key>[a-z_]+)\]\s*(?P<title>.+?)\s*$", re.MULTILINE)


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_lesson_file(path: Path) -> dict:
    """Parse a lesson Markdown file: YAML front-matter + `## [key] Title` sections."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"{path.name}: missing front-matter")
    _, fm, body = text.split("---", 2)
    meta = yaml.safe_load(fm) or {}
    sections = []
    matches = list(SECTION_RE.finditer(body))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append({"key": m["key"], "title": m["title"], "body": body[m.end():end].strip()})
    if not sections:
        raise ValueError(f"{path.name}: no sections found")
    meta["sections"] = sections
    meta.setdefault("slug", path.stem)
    return meta


def _upsert(db: Session, model, slug: str, **fields):
    obj = db.scalar(select(model).where(model.slug == slug))
    if obj is None:
        obj = model(slug=slug, **fields)
        db.add(obj)
    else:
        for k, v in fields.items():
            setattr(obj, k, v)
    return obj


def load_curriculum(db: Session, content_dir: Path) -> None:
    data = _read_yaml(content_dir / "curriculum.yaml")
    track_order: dict[str, int] = {}
    for mod in data["modules"]:
        track = mod.get("track", "ai-engineer")
        track_order[track] = m_order = track_order.get(track, 0) + 1   # modules are numbered within their track
        module = _upsert(db, Module, mod["slug"], order=m_order, title=mod["title"],
                         description=mod["description"], icon=mod.get("icon", "book"), track=track)
        db.flush()
        t_order = 0
        for chapter in mod["chapters"]:
            for t in chapter["topics"]:
                t_order += 1
                if isinstance(t, str):  # compact form: "slug | Title" or "slug | Title | @canonical-slug"
                    parts = [p.strip() for p in t.split("|")]
                    t = {"slug": parts[0], "title": parts[1]}
                    if len(parts) > 2 and parts[2].startswith("@"):
                        t["alias_of"] = parts[2][1:]
                _upsert(db, Topic, t["slug"], module_id=module.id, chapter=chapter["title"], title=t["title"],
                        order=t_order, est_minutes=t.get("minutes", 30), alias_of=t.get("alias_of"), has_lesson=False)
    db.flush()

    phase_order: dict[str, int] = {}
    for phase in data.get("phases", []):
        track = phase.setdefault("track", "ai-engineer")
        phase_order[track] = p_order = phase_order.get(track, 0) + 1
        _upsert(db, LearningPath, phase["slug"], order=p_order, title=phase["title"], data=phase)


def load_lessons(db: Session, content_dir: Path) -> int:
    count = 0
    for path in sorted((content_dir / "lessons").glob("*.md")):
        try:
            meta = parse_lesson_file(path)
        except Exception as exc:  # content errors should be loud but not crash the server
            log.error("Failed to parse lesson %s: %s", path.name, exc)
            continue
        topic = db.scalar(select(Topic).where(Topic.slug == meta["slug"]))
        if topic is None:
            log.warning("Lesson %s has no matching topic in curriculum.yaml", meta["slug"])
            continue
        topic.has_lesson = True
        if meta.get("minutes"):
            topic.est_minutes = meta["minutes"]
        extra = {k: meta.get(k, []) for k in ("practice", "interview")}
        sections = meta["sections"]
        lesson = topic.lesson or Lesson(topic_id=topic.id)
        lesson.summary = meta.get("summary", "")
        lesson.difficulty = meta.get("difficulty", "beginner")
        lesson.prerequisites = meta.get("prerequisites", [])
        lesson.visualizations = meta.get("visualizations", [])
        lesson.next_slug = meta.get("next")
        lesson.tags = meta.get("tags", [])
        lesson.sections = sections + [{"key": "_structured", "title": "", "body": "", "data": extra}]
        db.add(lesson)
        db.flush()

        quiz_items = meta.get("quiz", [])
        if quiz_items:
            quiz = db.scalar(select(Quiz).where(Quiz.topic_id == topic.id))
            if quiz is None:
                quiz = Quiz(topic_id=topic.id, title=f"{topic.title} – knowledge check")
                db.add(quiz)
                db.flush()
            # Replace questions (attempts store their own answer snapshot, so this is safe).
            for q in list(quiz.questions):
                db.delete(q)
            db.flush()
            for i, q in enumerate(quiz_items):
                kind = q.get("kind", "mcq")
                if kind == "mcq":
                    answer = {"index": q["answer"]}
                elif kind == "numeric":
                    answer = {"value": q["answer"], "tolerance": q.get("tolerance", 0.01)}
                else:
                    answer = {"keywords": q.get("keywords", [])}
                db.add(Question(quiz_id=quiz.id, order=i, kind=kind, prompt=q["prompt"],
                                options=q.get("options", []), answer=answer, explanation=q.get("explanation", "")))
        count += 1
    return count


def load_projects(db: Session, content_dir: Path) -> None:
    for path in sorted((content_dir / "projects").glob("*.yaml")):
        for p in _read_yaml(path):
            milestones = p.pop("milestones", [])
            project = _upsert(db, Project, p["slug"], title=p["title"], tier=p["tier"], summary=p["summary"], data=p)
            db.flush()
            existing = {m.key: m for m in project.milestones}
            for i, m in enumerate(milestones):
                ms = existing.get(m["key"]) or ProjectMilestone(project_id=project.id, key=m["key"])
                ms.order, ms.title, ms.description = i, m["title"], m["description"]
                ms.checkpoints = m.get("checkpoints", [])
                db.add(ms)


def load_challenges(db: Session, content_dir: Path) -> None:
    for path in sorted((content_dir / "coding").glob("*.yaml")):
        for c in _read_yaml(path):
            _upsert(db, CodingChallenge, c["slug"], title=c["title"], category=c["category"],
                    difficulty=c["difficulty"], language=c.get("language", "python"), data=c,
                    topic_slug=c.get("topic"))


def load_interview(db: Session, content_dir: Path) -> None:
    for path in sorted((content_dir / "interview").glob("*.yaml")):
        doc = _read_yaml(path)
        category = doc["category"]
        for q in doc["questions"]:
            _upsert(db, InterviewQuestion, q["slug"], category=category, subcategory=q.get("subcategory", "General"),
                    difficulty=q.get("difficulty", "intermediate"), kind=q.get("kind", doc.get("kind", "concept")),
                    question=q["question"], answer=q["answer"], key_points=q.get("key_points", []),
                    roles=q.get("roles", []), related_topic=q.get("topic"), details=q.get("details", {}))


def load_resources(db: Session, content_dir: Path) -> None:
    for r in _read_yaml(content_dir / "resources.yaml"):
        _upsert(db, Resource, r["slug"], title=r["title"], url=r["url"], category=r["category"],
                source_type=r["source_type"], description=r["description"], tags=r.get("tags", []))


def load_all_content(db: Session) -> dict:
    content_dir = get_settings().content_dir
    load_curriculum(db, content_dir)
    lessons = load_lessons(db, content_dir)
    load_projects(db, content_dir)
    load_challenges(db, content_dir)
    load_interview(db, content_dir)
    load_resources(db, content_dir)
    db.commit()
    log.info("Content loaded: %d lessons", lessons)
    return {"lessons": lessons}
