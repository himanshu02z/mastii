"""Tests for dataset loading and skill normalization."""

import pandas as pd
import pytest

from recommendation.preprocessing import (
    DatasetError,
    build_candidate_text,
    clean_jobs_frame,
    load_jobs,
    normalize_skill,
    normalize_skill_list,
    normalize_text,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (" Python ", "python"),
        ("PYTHON", "python"),
        ("python programming", "python"),
        ("Py", "python"),
        ("ML", "machine learning"),
        ("JS", "javascript"),
        ("Power   BI", "power bi"),
        ("Node.js", "node.js"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_skill(raw, expected):
    assert normalize_skill(raw) == expected


def test_normalize_skill_list_handles_duplicates_and_blanks():
    assert normalize_skill_list(["Python", " python ", "PY", "", None, "SQL"]) == {
        "python",
        "sql",
    }


def test_normalize_skill_list_parses_comma_separated_string():
    assert normalize_skill_list("Python, SQL , Excel") == {"python", "sql", "excel"}


def test_normalize_skill_list_supports_custom_aliases():
    aliases = {"golang": "go"}
    assert normalize_skill_list(["Golang"], aliases=aliases) == {"go"}


def test_normalize_skill_list_rejects_unsupported_type():
    with pytest.raises(TypeError):
        normalize_skill_list(42)


def test_normalize_text_collapses_whitespace():
    assert normalize_text("  Data   Analyst \n") == "data analyst"


def test_build_candidate_text_includes_skills_and_summary():
    text = build_candidate_text({"skills": ["Python"], "summary": "Loves SQL"})
    assert "python" in text and "sql" in text


def test_load_jobs_reads_demo_dataset(dataset_path):
    jobs = load_jobs(dataset_path)
    assert len(jobs) >= 10
    assert all(job.job_id for job in jobs)
    assert any(job.job_title == "Data Analyst" for job in jobs)


def test_load_jobs_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_jobs(tmp_path / "nope.csv")


def test_clean_jobs_frame_requires_columns():
    with pytest.raises(DatasetError):
        clean_jobs_frame(pd.DataFrame({"job_id": ["J1"]}))


def test_clean_jobs_frame_handles_missing_values_and_duplicates():
    frame = pd.DataFrame(
        [
            {
                "job_id": "J1",
                "job_title": "Data Analyst",
                "skills": "Python, SQL",
                "experience_required": None,
                "education_required": None,
                "location": "Delhi",
                "salary": "not-a-number",
                "description": None,
            },
            {
                "job_id": "J1",
                "job_title": "Duplicate",
                "skills": "Python",
                "experience_required": 1,
                "education_required": "Bachelor",
                "location": "Delhi",
                "salary": 100,
                "description": "dup",
            },
            {
                "job_id": "",
                "job_title": "No id",
                "skills": "Python",
                "experience_required": 1,
                "education_required": "Bachelor",
                "location": "Delhi",
                "salary": 100,
                "description": "x",
            },
        ]
    )
    cleaned = clean_jobs_frame(frame)
    assert list(cleaned["job_id"]) == ["J1"]
    assert cleaned.loc[0, "experience_required"] == 0.0
    assert pd.isna(cleaned.loc[0, "salary"])
    assert cleaned.loc[0, "description"] == ""
