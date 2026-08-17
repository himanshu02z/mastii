"""Component scores and the configurable weighted final score."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from .preprocessing import normalize_text

#: Illustrative starting weights, not a final project decision.
#: The design document's "50% skill" budget is split into an exact skill match
#: part and a TF-IDF text similarity part so both stay visible for tuning.
DEFAULT_WEIGHTS: dict[str, float] = {
    "skill": 0.40,
    "similarity": 0.10,
    "experience": 0.20,
    "location": 0.10,
    "salary": 0.10,
    "education": 0.10,
}

#: Ordered education levels; higher rank satisfies a lower requirement.
DEFAULT_EDUCATION_LEVELS: dict[str, int] = {
    "none": 0,
    "high school": 1,
    "diploma": 2,
    "bachelor": 3,
    "master": 4,
    "phd": 5,
}

#: Substrings mapped onto the levels above, so "BTech CSE" counts as Bachelor.
DEFAULT_EDUCATION_ALIASES: dict[str, str] = {
    "btech": "bachelor",
    "b tech": "bachelor",
    "be": "bachelor",
    "bsc": "bachelor",
    "bca": "bachelor",
    "bachelors": "bachelor",
    "undergraduate": "bachelor",
    "mtech": "master",
    "m tech": "master",
    "msc": "master",
    "mca": "master",
    "mba": "master",
    "masters": "master",
    "postgraduate": "master",
    "doctorate": "phd",
    "12th": "high school",
    "intermediate": "high school",
}

#: Locations that are compatible with any candidate preference.
DEFAULT_REMOTE_LOCATIONS: frozenset[str] = frozenset({"remote", "anywhere", "work from home"})


@dataclass
class ScoringConfig:
    """Tunable configuration for all scoring components.

    Attributes:
        weights: Final-score weights per component; must sum to 1.0.
        default_skill_weight: Weight used for required skills without an
            explicit weight in the job's ``skill_weights``.
        experience_penalty_per_year: Points removed per year the candidate is
            short of the requirement.
        experience_overqualified_penalty_per_year: Points removed per year the
            candidate exceeds the requirement (0 disables the penalty).
        education_penalty_per_level: Points removed per education level short.
        education_unknown_score: Score when either education value is unknown.
        location_mismatch_score: Score for a different, non-remote location.
        location_unknown_score: Score when either location is unknown.
        salary_unknown_score: Score when salary or preference is unknown.
        salary_shortfall_tolerance: Relative shortfall (0-1) that still scores
            100 (e.g. 0.1 accepts an offer 10% below the preference).
    """

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    default_skill_weight: float = 1.0
    experience_penalty_per_year: float = 25.0
    experience_overqualified_penalty_per_year: float = 0.0
    education_levels: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_EDUCATION_LEVELS)
    )
    education_aliases: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_EDUCATION_ALIASES)
    )
    education_penalty_per_level: float = 35.0
    education_unknown_score: float = 60.0
    remote_locations: frozenset[str] = DEFAULT_REMOTE_LOCATIONS
    location_mismatch_score: float = 40.0
    location_unknown_score: float = 60.0
    salary_unknown_score: float = 60.0
    salary_shortfall_tolerance: float = 0.10

    def __post_init__(self) -> None:
        validate_weights(self.weights)
        if not 0.0 <= self.salary_shortfall_tolerance < 1.0:
            raise ValueError("salary_shortfall_tolerance must be in [0, 1)")


def validate_weights(weights: Mapping[str, float], tolerance: float = 1e-6) -> None:
    """Raise :class:`ValueError` unless weights are non-negative and sum to 1."""
    if not weights:
        raise ValueError("weights must not be empty")
    for name, weight in weights.items():
        if weight < 0:
            raise ValueError(f"weight for {name!r} must be non-negative")
    total = sum(weights.values())
    if abs(total - 1.0) > tolerance:
        raise ValueError(f"weights must sum to 1.0, got {total:.6f}")


def calculate_experience_score(
    candidate_experience: float,
    required_experience: float,
    config: ScoringConfig | None = None,
) -> float:
    """Score (0-100) for how well experience matches the requirement.

    Meeting or exceeding the requirement scores 100; every missing year removes
    ``experience_penalty_per_year`` points, floored at 0. Over-qualification is
    only penalised when ``experience_overqualified_penalty_per_year`` is set.
    """
    cfg = config or ScoringConfig()
    candidate = max(float(candidate_experience or 0.0), 0.0)
    required = max(float(required_experience or 0.0), 0.0)
    if candidate >= required:
        excess = candidate - required
        penalty = excess * cfg.experience_overqualified_penalty_per_year
        return round(_clamp(100.0 - penalty), 4)
    shortfall = required - candidate
    return round(_clamp(100.0 - shortfall * cfg.experience_penalty_per_year), 4)


def resolve_education_level(
    education: str, config: ScoringConfig | None = None
) -> int | None:
    """Map free-text education onto a numeric level, or ``None`` if unknown."""
    cfg = config or ScoringConfig()
    text = normalize_text(education)
    if not text:
        return None
    if text in cfg.education_levels:
        return cfg.education_levels[text]
    for alias, canonical in sorted(cfg.education_aliases.items(), key=lambda item: -len(item[0])):
        if _contains_phrase(text, alias):
            return cfg.education_levels.get(canonical)
    for name, level in sorted(cfg.education_levels.items(), key=lambda item: -len(item[0])):
        if _contains_phrase(text, name):
            return level
    return None


def calculate_education_score(
    candidate_education: str,
    required_education: str,
    config: ScoringConfig | None = None,
) -> float:
    """Score (0-100) comparing candidate education against the requirement."""
    cfg = config or ScoringConfig()
    required_level = resolve_education_level(required_education, cfg)
    if required_level is None:
        return 100.0
    candidate_level = resolve_education_level(candidate_education, cfg)
    if candidate_level is None:
        return cfg.education_unknown_score
    if candidate_level >= required_level:
        return 100.0
    gap = required_level - candidate_level
    return round(_clamp(100.0 - gap * cfg.education_penalty_per_level), 4)


def calculate_location_score(
    candidate_location: str,
    job_location: str,
    config: ScoringConfig | None = None,
) -> float:
    """Score (0-100) for location compatibility (remote jobs always match)."""
    cfg = config or ScoringConfig()
    job = normalize_text(job_location)
    candidate = normalize_text(candidate_location)
    if job in cfg.remote_locations or candidate in cfg.remote_locations:
        return 100.0
    if not job or not candidate:
        return cfg.location_unknown_score
    if job == candidate:
        return 100.0
    return cfg.location_mismatch_score


def calculate_salary_score(
    salary_preference: float | None,
    job_salary: float | None,
    config: ScoringConfig | None = None,
) -> float:
    """Score (0-100) for how well the offered salary meets the preference.

    Salary is only one optional ranking factor and is not treated as a proxy
    for job quality. Offers at or above the preference (within the configured
    tolerance) score 100; below that the score decays linearly with the
    relative shortfall.
    """
    cfg = config or ScoringConfig()
    if salary_preference is None or job_salary is None:
        return cfg.salary_unknown_score
    preference = float(salary_preference)
    offered = float(job_salary)
    if preference <= 0:
        return 100.0
    ratio = offered / preference
    if ratio >= 1.0 - cfg.salary_shortfall_tolerance:
        return 100.0
    return round(_clamp(100.0 * ratio / (1.0 - cfg.salary_shortfall_tolerance)), 4)


def calculate_final_score(
    component_scores: Mapping[str, float],
    weights: Mapping[str, float] | None = None,
) -> float:
    """Combine component scores into a weighted 0-100 final score.

    Only components present in ``weights`` contribute. A missing component
    score raises, so scoring bugs surface instead of silently counting as zero.
    """
    active_weights = dict(weights) if weights is not None else dict(DEFAULT_WEIGHTS)
    validate_weights(active_weights)
    missing = [name for name in active_weights if name not in component_scores]
    if missing:
        raise KeyError(f"missing component scores: {sorted(missing)}")
    total = sum(
        float(component_scores[name]) * weight for name, weight in active_weights.items()
    )
    return round(_clamp(total), 4)


def _contains_phrase(text: str, phrase: str) -> bool:
    """Return whether ``phrase`` appears in ``text`` on word boundaries."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp ``value`` into the inclusive ``[low, high]`` range."""
    return max(low, min(high, value))
