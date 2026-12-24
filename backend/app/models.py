"""Database models.

Content tables (modules, topics, lessons, quizzes, projects, challenges, interview
questions, resources) are seeded from the version-controlled files in /content on
startup. User tables hold everything a learner produces.
"""
from datetime import date, datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from .database import Base


class UTCDateTime(TypeDecorator):
    """Timezone-aware UTC datetimes on every backend.

    PostgreSQL keeps the offset, but SQLite returns naive values; without this the
    API would emit timestamps with no offset and browsers would read them as local time.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc) if value is not None else None

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ───────────────────────────── Users ─────────────────────────────
class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    # Unused since Clerk became the only sign-in; both columns stay so existing databases still match.
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    google_sub: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    role: Mapped[str] = mapped_column(String(20), default="learner")  # learner | admin
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    profile: Mapped["UserProfile"] = relationship(back_populates="user", uselist=False, cascade="all, delete-orphan")


class UserProfile(Base):
    __tablename__ = "user_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    skill_level: Mapped[str] = mapped_column(String(20), default="beginner")
    target_role: Mapped[str] = mapped_column(String(60), default="ai_engineer")
    schedule_months: Mapped[int] = mapped_column(Integer, default=6)
    weekly_goal_hours: Mapped[float] = mapped_column(Float, default=8)
    start_date: Mapped[date] = mapped_column(Date, default=date.today)
    preferred_difficulty: Mapped[str] = mapped_column(String(20), default="beginner")
    theme: Mapped[str] = mapped_column(String(10), default="dark")

    user: Mapped[User] = relationship(back_populates="profile")


# ─────────────────────────── Curriculum ──────────────────────────
class LearningPath(Base):
    """A roadmap phase (Phase 1 … Phase 10)."""

    __tablename__ = "learning_paths"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    order: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(200))
    data: Mapped[dict] = mapped_column(JSON)  # objectives, assignments, criteria, module slugs …


class Module(Base):
    __tablename__ = "modules"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    order: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    icon: Mapped[str] = mapped_column(String(40), default="book")
    track: Mapped[str] = mapped_column(String(40), default="ai-engineer")
    topics: Mapped[list["Topic"]] = relationship(back_populates="module", order_by="Topic.order")


class Topic(Base):
    __tablename__ = "topics"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    module_id: Mapped[int] = mapped_column(ForeignKey("modules.id"))
    chapter: Mapped[str] = mapped_column(String(200))
    title: Mapped[str] = mapped_column(String(200))
    order: Mapped[int] = mapped_column(Integer)
    has_lesson: Mapped[bool] = mapped_column(Boolean, default=False)
    est_minutes: Mapped[int] = mapped_column(Integer, default=30)
    # Cross-listed topics (e.g. "Gradient descent" under Calculus and Optimization) point to one canonical lesson.
    alias_of: Mapped[str | None] = mapped_column(String(120), nullable=True)

    module: Mapped[Module] = relationship(back_populates="topics")
    lesson: Mapped["Lesson | None"] = relationship(back_populates="topic", uselist=False)


class Lesson(Base):
    __tablename__ = "lessons"
    id: Mapped[int] = mapped_column(primary_key=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id"), unique=True)
    summary: Mapped[str] = mapped_column(Text)
    difficulty: Mapped[str] = mapped_column(String(20), default="beginner")
    prerequisites: Mapped[list] = mapped_column(JSON, default=list)
    visualizations: Mapped[list] = mapped_column(JSON, default=list)
    next_slug: Mapped[str | None] = mapped_column(String(120), nullable=True)
    sections: Mapped[list] = mapped_column(JSON)  # [{key, title, body, level}]
    tags: Mapped[list] = mapped_column(JSON, default=list)

    topic: Mapped[Topic] = relationship(back_populates="lesson")


class Quiz(Base):
    __tablename__ = "quizzes"
    id: Mapped[int] = mapped_column(primary_key=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id"), unique=True)
    title: Mapped[str] = mapped_column(String(200))
    questions: Mapped[list["Question"]] = relationship(back_populates="quiz", order_by="Question.order", cascade="all, delete-orphan")


class Question(Base):
    __tablename__ = "questions"
    id: Mapped[int] = mapped_column(primary_key=True)
    quiz_id: Mapped[int] = mapped_column(ForeignKey("quizzes.id", ondelete="CASCADE"))
    order: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(20))  # mcq | numeric | text
    prompt: Mapped[str] = mapped_column(Text)
    options: Mapped[list] = mapped_column(JSON, default=list)
    answer: Mapped[dict] = mapped_column(JSON)  # {"index": 2} | {"value": 3.5, "tolerance": 0.01} | {"keywords": [...]}
    explanation: Mapped[str] = mapped_column(Text)
    quiz: Mapped[Quiz] = relationship(back_populates="questions")


# ─────────────────────── Projects / Coding / Interview ───────────────────────
class Project(Base):
    __tablename__ = "projects"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(120), unique=True)
    title: Mapped[str] = mapped_column(String(200))
    tier: Mapped[str] = mapped_column(String(30))
    summary: Mapped[str] = mapped_column(Text)
    data: Mapped[dict] = mapped_column(JSON)
    milestones: Mapped[list["ProjectMilestone"]] = relationship(back_populates="project", order_by="ProjectMilestone.order", cascade="all, delete-orphan")


class ProjectMilestone(Base):
    __tablename__ = "project_milestones"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    order: Mapped[int] = mapped_column(Integer)
    key: Mapped[str] = mapped_column(String(80))
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    checkpoints: Mapped[list] = mapped_column(JSON, default=list)
    project: Mapped[Project] = relationship(back_populates="milestones")


class UserMilestone(Base):
    __tablename__ = "user_milestones"
    __table_args__ = (UniqueConstraint("user_id", "milestone_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    milestone_id: Mapped[int] = mapped_column(ForeignKey("project_milestones.id", ondelete="CASCADE"))
    completed_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    notes: Mapped[str] = mapped_column(Text, default="")


class CodingChallenge(Base):
    __tablename__ = "coding_challenges"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(120), unique=True)
    title: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(60))
    difficulty: Mapped[str] = mapped_column(String(20))
    language: Mapped[str] = mapped_column(String(20), default="python")
    data: Mapped[dict] = mapped_column(JSON)  # description, examples, constraints, hints, starter, tests, solution …
    topic_slug: Mapped[str | None] = mapped_column(String(120), nullable=True)


class CodingSubmission(Base):
    __tablename__ = "coding_submissions"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    challenge_id: Mapped[int] = mapped_column(ForeignKey("coding_challenges.id", ondelete="CASCADE"))
    code: Mapped[str] = mapped_column(Text)
    passed: Mapped[int] = mapped_column(Integer)
    total: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))  # accepted | failed | error
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class InterviewQuestion(Base):
    __tablename__ = "interview_questions"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(140), unique=True)
    category: Mapped[str] = mapped_column(String(40), index=True)
    subcategory: Mapped[str] = mapped_column(String(80))
    difficulty: Mapped[str] = mapped_column(String(20))
    kind: Mapped[str] = mapped_column(String(20), default="concept")  # concept | system_design | behavioral | coding
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    key_points: Mapped[list] = mapped_column(JSON, default=list)
    roles: Mapped[list] = mapped_column(JSON, default=list)
    related_topic: Mapped[str | None] = mapped_column(String(120), nullable=True)
    details: Mapped[dict] = mapped_column(JSON, default=dict)


class MockInterviewSession(Base):
    __tablename__ = "mock_interview_sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    mode: Mapped[str] = mapped_column(String(60))
    category: Mapped[str] = mapped_column(String(40))
    difficulty: Mapped[str] = mapped_column(String(20))
    time_limit_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    question_ids: Mapped[list] = mapped_column(JSON)
    responses: Mapped[list] = mapped_column(JSON, default=list)  # [{question_id, answer, evaluation}]
    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="in_progress")
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class Resource(Base):
    __tablename__ = "resources"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(140), unique=True)
    title: Mapped[str] = mapped_column(String(300))
    url: Mapped[str] = mapped_column(String(500))
    category: Mapped[str] = mapped_column(String(40))  # docs | paper | book | repo | dataset | course | blog | tool
    source_type: Mapped[str] = mapped_column(String(30))  # official | community | recommended
    description: Mapped[str] = mapped_column(Text)
    tags: Mapped[list] = mapped_column(JSON, default=list)


# ─────────────────────────── Learner state ───────────────────────────
class LessonProgress(Base):
    __tablename__ = "lesson_progress"
    __table_args__ = (UniqueConstraint("user_id", "topic_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id", ondelete="CASCADE"))
    sections_read: Mapped[list] = mapped_column(JSON, default=list)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)
    time_spent_seconds: Mapped[int] = mapped_column(Integer, default=0)
    first_opened: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    last_visited: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class AssessmentAttempt(Base):
    __tablename__ = "assessment_attempts"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    quiz_id: Mapped[int] = mapped_column(ForeignKey("quizzes.id", ondelete="CASCADE"))
    score: Mapped[float] = mapped_column(Float)  # 0..1
    correct: Mapped[int] = mapped_column(Integer)
    total: Mapped[int] = mapped_column(Integer)
    answers: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class SkillMastery(Base):
    __tablename__ = "skill_mastery"
    __table_args__ = (UniqueConstraint("user_id", "topic_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id", ondelete="CASCADE"))
    level: Mapped[str] = mapped_column(String(20), default="not_started")
    score: Mapped[float] = mapped_column(Float, default=0)  # evidence score 0..100
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class DailyActivity(Base):
    """One row per user per day – drives streaks and weekly hours."""

    __tablename__ = "daily_activity"
    __table_args__ = (UniqueConstraint("user_id", "day"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    day: Mapped[date] = mapped_column(Date)
    seconds: Mapped[int] = mapped_column(Integer, default=0)
    lessons: Mapped[int] = mapped_column(Integer, default=0)
    quizzes: Mapped[int] = mapped_column(Integer, default=0)
    problems: Mapped[int] = mapped_column(Integer, default=0)


class Bookmark(Base):
    __tablename__ = "bookmarks"
    __table_args__ = (UniqueConstraint("user_id", "kind", "ref_slug"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(30))  # topic | project | challenge | question | resource
    ref_slug: Mapped[str] = mapped_column(String(140))
    title: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class Note(Base):
    __tablename__ = "notes"
    __table_args__ = (UniqueConstraint("user_id", "topic_slug"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    topic_slug: Mapped[str] = mapped_column(String(120))
    content: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, onupdate=utcnow)
