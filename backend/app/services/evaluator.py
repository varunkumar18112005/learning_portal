"""Interview answer evaluation.

A transparent rubric matcher checks which key points the answer covers (each key
point carries a list of accepted terms). No external AI service is used.
"""
from __future__ import annotations

import re

from ..models import InterviewQuestion


def parse_key_point(raw: str) -> tuple[str, list[str]]:
    """'Point text :: term a, term b' -> ('Point text', ['term a', 'term b'])."""
    if "::" in raw:
        point, terms = raw.split("::", 1)
        return point.strip(), [t.strip().lower() for t in terms.split(",") if t.strip()]
    words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z\-]{4,}", raw.lower())]
    return raw.strip(), words[:3]


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def rubric_evaluate(q: InterviewQuestion, answer: str) -> dict:
    text = _normalise(answer)
    covered, missing = [], []
    for raw in q.key_points:
        point, terms = parse_key_point(raw)
        if any(term in text for term in terms):
            covered.append(point)
        else:
            missing.append(point)
    total = max(1, len(q.key_points))
    coverage = len(covered) / total
    words = len(text.split())
    length_factor = 1.0 if words >= 40 else 0.6 + 0.4 * (words / 40)
    score = round(10 * coverage * length_factor, 1)
    if not answer.strip():
        score = 0.0
    feedback = []
    if score >= 8:
        feedback.append("Strong answer that covers the essential ideas.")
    elif score >= 5:
        feedback.append("Reasonable answer, but some important points are missing.")
    else:
        feedback.append("The answer misses most of what an interviewer listens for.")
    if words < 40 and answer.strip():
        feedback.append("Expand the answer: interviewers expect a definition, the reasoning behind it, and an example.")
    return {
        "score": score,
        "method": "rubric",
        "strengths": covered,
        "missing": missing,
        "feedback": " ".join(feedback),
        "model_answer": q.answer,
    }


async def evaluate(q: InterviewQuestion, answer: str) -> dict:
    return rubric_evaluate(q, answer)
