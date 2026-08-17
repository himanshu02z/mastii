"""Tests for ranking, top-N behaviour and the JSON-friendly output."""

import json

import pytest

from recommendation.preprocessing import load_jobs
from recommendation.recommender import recommend_jobs
from recommendation.scoring import ScoringConfig


def test_best_job_ranks_first(candidate, jobs):
    results = recommend_jobs(candidate, jobs, top_n=3)
    assert results[0]["job_id"] == "J001"
    assert results[0]["final_score"] >= results[1]["final_score"] >= results[2]["final_score"]


def test_matched_and_missing_skills_are_reported(candidate, jobs):
    top = recommend_jobs(candidate, jobs, top_n=1)[0]
    assert top["matched_skills"] == ["pandas", "python", "sql"]
    assert top["missing_skills"] == ["excel", "power bi"]


def test_top_n_limits_results(candidate, dataset_path):
    jobs = load_jobs(dataset_path)
    assert len(jobs) >= 10
    assert len(recommend_jobs(candidate, jobs, top_n=5)) == 5
    assert len(recommend_jobs(candidate, jobs, top_n=1)) == 1
    assert len(recommend_jobs(candidate, jobs, top_n=0)) == len(jobs)


def test_results_are_json_serializable(candidate, dataset_path):
    results = recommend_jobs(candidate, load_jobs(dataset_path), top_n=5)
    encoded = json.dumps(results)
    assert json.loads(encoded) == results
    for result in results:
        assert isinstance(result["final_score"], float)
        assert set(result["component_scores"]) == {
            "skill",
            "similarity",
            "experience",
            "location",
            "education",
            "salary",
        }


def test_scores_stay_within_range(candidate, dataset_path):
    for result in recommend_jobs(candidate, load_jobs(dataset_path), top_n=0):
        assert 0.0 <= result["final_score"] <= 100.0
        for score in result["component_scores"].values():
            assert 0.0 <= score <= 100.0


def test_empty_job_list_returns_empty(candidate):
    assert recommend_jobs(candidate, []) == []


def test_candidate_with_no_skills_still_scores(candidate, jobs):
    candidate["skills"] = []
    results = recommend_jobs(candidate, jobs, top_n=3)
    assert len(results) == 3
    assert all(result["matched_skills"] == [] for result in results)
    assert all(result["component_scores"]["skill"] == 0.0 for result in results)


def test_duplicate_and_messy_candidate_skills_are_deduplicated(candidate, jobs):
    candidate["skills"] = ["Python", " python ", "PY", "SQL", "Pandas"]
    top = recommend_jobs(candidate, jobs, top_n=1)[0]
    assert top["matched_skills"] == ["pandas", "python", "sql"]


def test_missing_optional_candidate_fields(jobs):
    results = recommend_jobs({"skills": ["Python"]}, jobs, top_n=2)
    assert len(results) == 2


def test_job_without_id_is_rejected(candidate):
    with pytest.raises(ValueError):
        recommend_jobs(candidate, [{"job_title": "No id"}])


def test_invalid_candidate_type_is_rejected(jobs):
    with pytest.raises(TypeError):
        recommend_jobs("not-a-candidate", jobs)


def test_custom_weights_can_change_the_ranking(candidate, jobs):
    skill_first = recommend_jobs(candidate, jobs, top_n=1, config=ScoringConfig())
    location_only = recommend_jobs(
        candidate,
        jobs,
        top_n=1,
        config=ScoringConfig(weights={"location": 1.0}),
    )
    assert skill_first[0]["job_id"] == "J001"
    assert location_only[0]["component_scores"]["location"] == 100.0


def test_job_skill_weights_are_applied(candidate, jobs):
    jobs[1]["skill_weights"] = {"python": 0.8, "sql": 0.1, "fastapi": 0.1}
    weighted = recommend_jobs(candidate, jobs, top_n=3)
    backend = next(item for item in weighted if item["job_id"] == "J002")
    assert backend["component_scores"]["skill"] == pytest.approx(90.0)


def test_ranking_is_deterministic(candidate, dataset_path):
    jobs = load_jobs(dataset_path)
    first = recommend_jobs(candidate, jobs, top_n=5)
    second = recommend_jobs(candidate, list(reversed(jobs)), top_n=5)
    assert [item["job_id"] for item in first] == [item["job_id"] for item in second]


def test_regression_top_five_on_demo_dataset(candidate, dataset_path):
    """Guard against unexpected ranking changes for a known profile/dataset."""
    results = recommend_jobs(candidate, load_jobs(dataset_path), top_n=5)
    assert [item["job_id"] for item in results] == [
        "J001",
        "J012",
        "J002",
        "J005",
        "J003",
    ]
