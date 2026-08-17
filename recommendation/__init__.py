"""Member 2 module: data/logic driven job recommendation engine."""

from .models import Candidate, Job, Recommendation
from .preprocessing import load_jobs, normalize_skill, normalize_skill_list
from .recommender import recommend_jobs
from .scoring import ScoringConfig

__all__ = [
    "Candidate",
    "Job",
    "Recommendation",
    "ScoringConfig",
    "load_jobs",
    "normalize_skill",
    "normalize_skill_list",
    "recommend_jobs",
]
