"""Mastery computation, activity tracking and streaks.

Mastery levels (evidence-based – opening a lesson is never enough to master it):
  not_started  no recorded activity
  learning     lesson opened
  practicing   lesson completed, or at least one assessment attempt
  proficient   lesson completed AND best quiz score >= 70%
  mastered     lesson completed AND the two most recent attempts are both >= 90%
               (or best >= 90% plus an accepted coding challenge linked to the topic)
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import (
    AssessmentAttempt,
    CodingChallenge,
    CodingSubmission,
    DailyActivity,
    LessonProgress,
    Quiz,
    SkillMastery,
    Topic,
)

LEVELS = ["not_started", "learning", "practicing", "proficient", "mastered"]


def record_activity(db: Session, user_id: int, *, seconds: int = 0, lessons: int = 0, quizzes: int = 0, problems: int = 0) -> None:
    today = date.today()
    row = db.scalar(select(DailyActivity).where(DailyActivity.user_id == user_id, DailyActivity.day == today))
    if row is None:
        row = DailyActivity(user_id=user_id, day=today, seconds=0, lessons=0, quizzes=0, problems=0)
        db.add(row)
    row.seconds += max(0, min(seconds, 3600))
    row.lessons += lessons
    row.quizzes += quizzes
    row.problems += problems


def compute_streak(db: Session, user_id: int) -> tuple[int, int]:
    """Return (current_streak, longest_streak) in days."""
    days = sorted({r for r in db.scalars(select(DailyActivity.day).where(DailyActivity.user_id == user_id))})
    if not days:
        return 0, 0
    longest = run = 1
    for a, b in zip(days, days[1:]):
        run = run + 1 if (b - a).days == 1 else 1
        longest = max(longest, run)
    current = 0
    cursor = date.today()
    day_set = set(days)
    if cursor not in day_set:
        cursor -= timedelta(days=1)  # streak survives until the end of today
    while cursor in day_set:
        current += 1
        cursor -= timedelta(days=1)
    return current, longest


def recompute_mastery(db: Session, user_id: int, topic: Topic) -> SkillMastery:
    progress = db.scalar(select(LessonProgress).where(LessonProgress.user_id == user_id, LessonProgress.topic_id == topic.id))
    quiz = db.scalar(select(Quiz).where(Quiz.topic_id == topic.id))
    attempts: list[AssessmentAttempt] = []
    if quiz:
        attempts = list(db.scalars(select(AssessmentAttempt).where(AssessmentAttempt.user_id == user_id, AssessmentAttempt.quiz_id == quiz.id).order_by(AssessmentAttempt.created_at.desc(), AssessmentAttempt.id.desc())))
    coding_ok = False
    challenge_ids = [c.id for c in db.scalars(select(CodingChallenge).where(CodingChallenge.topic_slug == topic.slug))]
    if challenge_ids:
        coding_ok = db.scalar(select(CodingSubmission.id).where(CodingSubmission.user_id == user_id, CodingSubmission.challenge_id.in_(challenge_ids), CodingSubmission.status == "accepted")) is not None

    best = max((a.score for a in attempts), default=0.0)
    completed = bool(progress and progress.completed)
    level = "not_started"
    if progress:
        level = "learning"
    if completed or attempts:
        level = "practicing"
    if completed and best >= 0.7:
        level = "proficient"
    recent_two = attempts[:2]
    if completed and ((len(recent_two) == 2 and all(a.score >= 0.9 for a in recent_two)) or (best >= 0.9 and coding_ok)):
        level = "mastered"

    reading = 0.0
    if progress:
        n_sections = max(1, len([x for x in (topic.lesson.sections if topic.lesson else []) if x.get("key") != "_structured"]))
        reading = 1.0 if completed else min(0.8, len(progress.sections_read) / n_sections)
    score = round(100 * (0.25 * reading + 0.6 * best + 0.15 * (1.0 if coding_ok else 0.0)), 1)

    row = db.scalar(select(SkillMastery).where(SkillMastery.user_id == user_id, SkillMastery.topic_id == topic.id))
    if row is None:
        row = SkillMastery(user_id=user_id, topic_id=topic.id)
        db.add(row)
    row.level, row.score, row.updated_at = level, score, datetime.now(timezone.utc)
    return row
