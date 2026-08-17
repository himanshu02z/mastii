"""Interpretable candidate/job skill matching and weighted skill scoring."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .preprocessing import normalize_skill, normalize_skill_list


def get_matched_skills(candidate_skills: Any, job_skills: Any) -> list[str]:
    """Return the normalized job skills the candidate already has (sorted)."""
    candidate = normalize_skill_list(candidate_skills)
    job = normalize_skill_list(job_skills)
    return sorted(job & candidate)


def get_missing_skills(candidate_skills: Any, job_skills: Any) -> list[str]:
    """Return the normalized job skills the candidate lacks (sorted)."""
    candidate = normalize_skill_list(candidate_skills)
    job = normalize_skill_list(job_skills)
    return sorted(job - candidate)


def calculate_basic_skill_score(candidate_skills: Any, job_skills: Any) -> float:
    """Percentage of the job's required skills the candidate has (0-100).

    A job with no listed skills cannot discriminate between candidates, so it
    scores ``0.0`` rather than dividing by zero.
    """
    job = normalize_skill_list(job_skills)
    if not job:
        return 0.0
    matched = job & normalize_skill_list(candidate_skills)
    return round(100.0 * len(matched) / len(job), 4)


def calculate_weighted_skill_score(
    candidate_skills: Any,
    job_skills: Any,
    skill_weights: Mapping[str, float] | None = None,
    default_weight: float = 1.0,
) -> float:
    """Skill score (0-100) where each required skill carries its own weight.

    The score is ``sum(weights of matched skills) / sum(weights of required
    skills) * 100``. Skills absent from ``skill_weights`` use ``default_weight``,
    so an empty weight map reproduces :func:`calculate_basic_skill_score`.
    Weight keys are normalized like any other skill name.
    """
    if default_weight < 0:
        raise ValueError("default_weight must be non-negative")
    job = normalize_skill_list(job_skills)
    if not job:
        return 0.0

    weights: dict[str, float] = {}
    for name, weight in (skill_weights or {}).items():
        value = float(weight)
        if value < 0:
            raise ValueError(f"skill weight for {name!r} must be non-negative")
        weights[normalize_skill(name)] = value

    matched = job & normalize_skill_list(candidate_skills)
    total = sum(weights.get(skill, default_weight) for skill in job)
    if total <= 0:
        return 0.0
    earned = sum(weights.get(skill, default_weight) for skill in matched)
    return round(100.0 * earned / total, 4)
