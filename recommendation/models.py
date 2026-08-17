"""Typed data models for the recommendation engine.

The models are intentionally plain dataclasses so that a FastAPI/backend layer
can convert them to and from JSON without depending on this package's
internals.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Candidate:
    """A candidate profile.

    Attributes:
        skills: Raw skill names, e.g. ``["Python", "SQL"]``.
        education: Free-text highest education, e.g. ``"BTech CSE"``.
        experience: Years of professional experience.
        location: Preferred work location, e.g. ``"Delhi"`` or ``"Remote"``.
        salary_preference: Desired annual salary in the dataset's currency.
        summary: Optional free text used for TF-IDF similarity.
    """

    skills: list[str] = field(default_factory=list)
    education: str = ""
    experience: float = 0.0
    location: str = ""
    salary_preference: float | None = None
    summary: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Candidate:
        """Build a candidate from a JSON-like mapping, ignoring unknown keys."""
        if not isinstance(data, Mapping):
            raise TypeError(f"candidate must be a mapping, got {type(data).__name__}")
        skills = data.get("skills") or []
        if isinstance(skills, str):
            skills = [skills]
        if not isinstance(skills, Sequence):
            raise TypeError("candidate['skills'] must be a string or a sequence")
        return cls(
            skills=[str(skill) for skill in skills],
            education=str(data.get("education") or ""),
            experience=_to_float(data.get("experience"), default=0.0),
            location=str(data.get("location") or ""),
            salary_preference=_optional_float(data.get("salary_preference")),
            summary=str(data.get("summary") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "skills": list(self.skills),
            "education": self.education,
            "experience": self.experience,
            "location": self.location,
            "salary_preference": self.salary_preference,
            "summary": self.summary,
        }


@dataclass
class Job:
    """A job posting.

    Attributes:
        job_id: Stable identifier, e.g. ``"J001"``.
        job_title: Human readable title.
        skills: Required skills.
        experience_required: Required years of experience.
        education_required: Required education level, e.g. ``"Bachelor"``.
        location: Job location, ``"Remote"`` is treated as always compatible.
        salary: Offered annual salary.
        description: Free text used for TF-IDF similarity.
        skill_weights: Optional per-skill importance weights.
    """

    job_id: str
    job_title: str = ""
    skills: list[str] = field(default_factory=list)
    experience_required: float = 0.0
    education_required: str = ""
    location: str = ""
    salary: float | None = None
    description: str = ""
    skill_weights: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Job:
        """Build a job from a JSON-like mapping, ignoring unknown keys."""
        if not isinstance(data, Mapping):
            raise TypeError(f"job must be a mapping, got {type(data).__name__}")
        if not data.get("job_id"):
            raise ValueError("job record is missing a non-empty 'job_id'")
        skills = data.get("skills") or []
        if isinstance(skills, str):
            skills = [part for part in skills.split(",")]
        weights = data.get("skill_weights") or {}
        if not isinstance(weights, Mapping):
            raise TypeError("job['skill_weights'] must be a mapping")
        return cls(
            job_id=str(data["job_id"]),
            job_title=str(data.get("job_title") or ""),
            skills=[str(skill) for skill in skills],
            experience_required=_to_float(data.get("experience_required"), default=0.0),
            education_required=str(data.get("education_required") or ""),
            location=str(data.get("location") or ""),
            salary=_optional_float(data.get("salary")),
            description=str(data.get("description") or ""),
            skill_weights={str(k): float(v) for k, v in weights.items()},
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "job_id": self.job_id,
            "job_title": self.job_title,
            "skills": list(self.skills),
            "experience_required": self.experience_required,
            "education_required": self.education_required,
            "location": self.location,
            "salary": self.salary,
            "description": self.description,
            "skill_weights": dict(self.skill_weights),
        }


@dataclass
class Recommendation:
    """A scored job recommendation with its explainability breakdown."""

    job_id: str
    job_title: str
    final_score: float
    component_scores: dict[str, float]
    matched_skills: list[str]
    missing_skills: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "job_id": self.job_id,
            "job_title": self.job_title,
            "final_score": self.final_score,
            "component_scores": dict(self.component_scores),
            "matched_skills": list(self.matched_skills),
            "missing_skills": list(self.missing_skills),
        }


def _to_float(value: Any, default: float) -> float:
    """Convert ``value`` to float, falling back to ``default`` for empty input."""
    parsed = _optional_float(value)
    return default if parsed is None else parsed


def _optional_float(value: Any) -> float | None:
    """Convert ``value`` to float, returning ``None`` for empty/invalid input."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return None if math.isnan(number) else number
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None
