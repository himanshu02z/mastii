"""Public entry point: rank jobs for a candidate and expose skill gaps."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .models import Candidate, Job, Recommendation
from .preprocessing import build_candidate_text, build_job_text, normalize_skill_list
from .scoring import (
    ScoringConfig,
    calculate_education_score,
    calculate_experience_score,
    calculate_final_score,
    calculate_location_score,
    calculate_salary_score,
)
from .similarity import calculate_text_similarities
from .skill_matching import (
    calculate_weighted_skill_score,
    get_matched_skills,
    get_missing_skills,
)


def recommend_jobs(
    candidate: Mapping[str, Any] | Candidate,
    jobs: Iterable[Mapping[str, Any] | Job],
    top_n: int = 5,
    config: ScoringConfig | None = None,
) -> list[dict[str, Any]]:
    """Rank ``jobs`` for ``candidate`` and return the top ``top_n`` matches.

    Args:
        candidate: Candidate profile as a mapping or :class:`Candidate`.
        jobs: Job records as mappings or :class:`Job` objects.
        top_n: Maximum number of recommendations to return; ``None`` or a
            non-positive value returns every job.
        config: Optional scoring configuration (weights, penalties, ...).

    Returns:
        JSON-friendly dictionaries sorted by descending ``final_score``, ties
        broken by more matched skills then job title then job id.

    Raises:
        TypeError: if candidate/job records are not mappings.
        ValueError: if a job record has no ``job_id`` or the config is invalid.
    """
    cfg = config or ScoringConfig()
    profile = candidate if isinstance(candidate, Candidate) else Candidate.from_dict(candidate)
    job_list = [job if isinstance(job, Job) else Job.from_dict(job) for job in jobs]
    if not job_list:
        return []

    candidate_skills = normalize_skill_list(profile.skills)
    candidate_text = build_candidate_text(profile.to_dict())
    similarities = calculate_text_similarities(
        candidate_text, [build_job_text(job) for job in job_list]
    )

    results = [
        _score_job(profile, job, candidate_skills, similarity, cfg)
        for job, similarity in zip(job_list, similarities)
    ]
    ranked = _sort_recommendations(results)
    if top_n is not None and top_n > 0:
        ranked = ranked[:top_n]
    return [recommendation.to_dict() for recommendation in ranked]


def _score_job(
    candidate: Candidate,
    job: Job,
    candidate_skills: set[str],
    similarity: float,
    config: ScoringConfig,
) -> Recommendation:
    """Score a single job and package it as a :class:`Recommendation`."""
    matched = get_matched_skills(candidate_skills, job.skills)
    missing = get_missing_skills(candidate_skills, job.skills)
    component_scores = {
        "skill": calculate_weighted_skill_score(
            candidate_skills,
            job.skills,
            job.skill_weights,
            default_weight=config.default_skill_weight,
        ),
        "similarity": similarity,
        "experience": calculate_experience_score(
            candidate.experience, job.experience_required, config
        ),
        "location": calculate_location_score(candidate.location, job.location, config),
        "education": calculate_education_score(
            candidate.education, job.education_required, config
        ),
        "salary": calculate_salary_score(
            candidate.salary_preference, job.salary, config
        ),
    }
    return Recommendation(
        job_id=job.job_id,
        job_title=job.job_title,
        final_score=calculate_final_score(component_scores, config.weights),
        component_scores=component_scores,
        matched_skills=matched,
        missing_skills=missing,
    )


def _sort_recommendations(
    recommendations: Sequence[Recommendation],
) -> list[Recommendation]:
    """Sort deterministically: score, matched skill count, title, then id."""
    return sorted(
        recommendations,
        key=lambda item: (
            -item.final_score,
            -len(item.matched_skills),
            item.job_title.lower(),
            item.job_id,
        ),
    )
