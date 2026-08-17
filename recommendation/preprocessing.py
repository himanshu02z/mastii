"""Dataset loading, cleaning and skill normalization."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .models import Job

REQUIRED_COLUMNS: tuple[str, ...] = (
    "job_id",
    "job_title",
    "skills",
    "experience_required",
    "education_required",
    "location",
    "salary",
    "description",
)

#: Default skill aliases. Keys and values are already normalized (lowercase).
#: Override or extend by passing ``aliases=`` to the normalization helpers.
DEFAULT_SKILL_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "python programming": "python",
    "ml": "machine learning",
    "dl": "deep learning",
    "js": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "powerbi": "power bi",
    "k8s": "kubernetes",
    "aws cloud": "aws",
    "gcp cloud": "gcp",
    "google cloud": "gcp",
    "ms excel": "excel",
    "nlp": "natural language processing",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
}

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s+#./-]")


class DatasetError(ValueError):
    """Raised when a job dataset is missing columns or cannot be parsed."""


def normalize_text(text: Any) -> str:
    """Lowercase text and collapse whitespace; ``None``/NaN become ``""``."""
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    return _WHITESPACE_RE.sub(" ", str(text)).strip().lower()


def normalize_skill(skill: Any, aliases: Mapping[str, str] | None = None) -> str:
    """Normalize a single skill name.

    Lowercases, strips whitespace and stray punctuation, then applies the alias
    table so that e.g. ``" PY "`` and ``"Python Programming"`` both become
    ``"python"``. Returns ``""`` for empty input.
    """
    cleaned = _PUNCTUATION_RE.sub(" ", normalize_text(skill))
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    table = DEFAULT_SKILL_ALIASES if aliases is None else aliases
    return table.get(cleaned, cleaned)


def normalize_skill_list(
    skills: Any, aliases: Mapping[str, str] | None = None
) -> set[str]:
    """Normalize a skill collection or comma separated string into a set.

    Duplicates and empty entries are removed.
    """
    if skills is None:
        return set()
    if isinstance(skills, float) and math.isnan(skills):
        return set()
    if isinstance(skills, str):
        raw_skills: Iterable[Any] = skills.split(",")
    elif isinstance(skills, Iterable):
        raw_skills = skills
    else:
        raise TypeError(f"cannot normalize skills of type {type(skills).__name__}")
    normalized = {normalize_skill(skill, aliases) for skill in raw_skills}
    normalized.discard("")
    return normalized


def build_candidate_text(candidate: Mapping[str, Any]) -> str:
    """Build the free-text blob used for TF-IDF similarity for a candidate."""
    parts = [
        " ".join(str(skill) for skill in (candidate.get("skills") or [])),
        str(candidate.get("education") or ""),
        str(candidate.get("summary") or ""),
        str(candidate.get("location") or ""),
    ]
    return normalize_text(" ".join(part for part in parts if part))


def build_job_text(job: Job) -> str:
    """Build the free-text blob used for TF-IDF similarity for a job."""
    parts = [job.job_title, " ".join(job.skills), job.description, job.location]
    return normalize_text(" ".join(part for part in parts if part))


def validate_columns(frame: pd.DataFrame) -> None:
    """Raise :class:`DatasetError` if required columns are missing."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DatasetError(f"dataset is missing required columns: {missing}")


def clean_jobs_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a raw jobs dataframe.

    Drops rows without a ``job_id``, fills missing text with empty strings and
    coerces numeric columns, leaving unknown salaries as ``NaN``.
    """
    validate_columns(frame)
    cleaned = frame.copy()
    cleaned["job_id"] = cleaned["job_id"].astype("string").str.strip()
    cleaned = cleaned[cleaned["job_id"].notna() & (cleaned["job_id"] != "")]
    cleaned = cleaned.drop_duplicates(subset="job_id", keep="first")

    for column in ("job_title", "skills", "education_required", "location", "description"):
        cleaned[column] = cleaned[column].astype("string").fillna("").str.strip()

    cleaned["experience_required"] = pd.to_numeric(
        cleaned["experience_required"], errors="coerce"
    ).fillna(0.0)
    cleaned["salary"] = pd.to_numeric(cleaned["salary"], errors="coerce")
    return cleaned.reset_index(drop=True)


def jobs_from_frame(frame: pd.DataFrame) -> list[Job]:
    """Convert a cleaned dataframe into :class:`Job` objects."""
    cleaned = clean_jobs_frame(frame)
    jobs: list[Job] = []
    for record in cleaned.to_dict(orient="records"):
        salary = record.get("salary")
        if isinstance(salary, float) and math.isnan(salary):
            record["salary"] = None
        jobs.append(Job.from_dict(record))
    return jobs


def load_jobs(path: str | Path) -> list[Job]:
    """Load, validate and clean a jobs CSV into :class:`Job` objects.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        DatasetError: if the CSV is empty or missing required columns.
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"jobs dataset not found: {csv_path}")
    try:
        frame = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise DatasetError(f"jobs dataset is empty: {csv_path}") from exc
    return jobs_from_frame(frame)
