"""Tests for baseline and weighted skill matching."""

import pytest

from recommendation.skill_matching import (
    calculate_basic_skill_score,
    calculate_weighted_skill_score,
    get_matched_skills,
    get_missing_skills,
)


def test_matched_and_missing_skills():
    candidate = ["Python", "SQL"]
    job = ["Python", "SQL", "Excel"]
    assert get_matched_skills(candidate, job) == ["python", "sql"]
    assert get_missing_skills(candidate, job) == ["excel"]


def test_matching_ignores_case_duplicates_and_aliases():
    candidate = ["  python ", "PY", "Machine Learning"]
    job = ["Python", "ML", "SQL"]
    assert get_matched_skills(candidate, job) == ["machine learning", "python"]
    assert get_missing_skills(candidate, job) == ["sql"]


def test_extra_candidate_skills_do_not_count_as_missing():
    assert get_missing_skills(["Python", "Go"], ["Python"]) == []


def test_basic_skill_score():
    assert calculate_basic_skill_score(["Python", "SQL"], ["Python", "SQL", "Excel"]) == pytest.approx(66.6667, abs=1e-3)
    assert calculate_basic_skill_score(["Python"], ["Python"]) == 100.0
    assert calculate_basic_skill_score([], ["Python"]) == 0.0


def test_basic_skill_score_with_no_required_skills():
    assert calculate_basic_skill_score(["Python"], []) == 0.0


def test_weighted_skill_score_favours_important_skills():
    job = ["Python", "Machine Learning", "Git"]
    weights = {"python": 0.45, "machine learning": 0.45, "git": 0.10}
    important = calculate_weighted_skill_score(["Python", "Machine Learning"], job, weights)
    minor = calculate_weighted_skill_score(["Git"], job, weights)
    assert important > minor
    assert important == pytest.approx(90.0)
    assert minor == pytest.approx(10.0)


def test_weighted_score_matches_basic_score_without_weights():
    candidate = ["Python", "SQL"]
    job = ["Python", "SQL", "Excel"]
    assert calculate_weighted_skill_score(candidate, job) == calculate_basic_skill_score(candidate, job)


def test_weighted_score_normalizes_weight_keys():
    score = calculate_weighted_skill_score(["Python"], ["Python", "SQL"], {"PY": 3.0, "sql": 1.0})
    assert score == pytest.approx(75.0)


def test_weighted_score_rejects_negative_weights():
    with pytest.raises(ValueError):
        calculate_weighted_skill_score(["Python"], ["Python"], {"python": -1.0})
