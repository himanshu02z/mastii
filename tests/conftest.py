"""Shared pytest fixtures for the recommendation engine tests."""

from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "jobs.csv"


@pytest.fixture()
def candidate() -> dict[str, Any]:
    """A fresher data candidate used across the tests."""
    return {
        "skills": ["Python", "SQL", "Pandas"],
        "education": "BTech CSE",
        "experience": 0,
        "location": "Delhi",
        "salary_preference": 500000,
        "summary": "Fresher interested in data analysis with Python and SQL.",
    }


@pytest.fixture()
def jobs() -> list[dict[str, Any]]:
    """A small in-memory job set with clearly different fits."""
    return [
        {
            "job_id": "J001",
            "job_title": "Data Analyst",
            "skills": ["Python", "SQL", "Pandas", "Excel", "Power BI"],
            "experience_required": 0,
            "education_required": "Bachelor",
            "location": "Delhi",
            "salary": 500000,
            "description": "Analyze data using Python SQL pandas Excel and Power BI.",
        },
        {
            "job_id": "J002",
            "job_title": "Backend Developer",
            "skills": ["Python", "SQL", "FastAPI"],
            "experience_required": 2,
            "education_required": "Bachelor",
            "location": "Pune",
            "salary": 800000,
            "description": "Build Python FastAPI services on SQL databases.",
        },
        {
            "job_id": "J003",
            "job_title": "Frontend Developer",
            "skills": ["JavaScript", "React", "CSS"],
            "experience_required": 3,
            "education_required": "Bachelor",
            "location": "Mumbai",
            "salary": 700000,
            "description": "Build React interfaces with JavaScript and CSS.",
        },
    ]


@pytest.fixture()
def dataset_path() -> Path:
    """Path to the synthetic demo dataset."""
    return DATASET_PATH
