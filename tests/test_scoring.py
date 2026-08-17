"""Tests for the component scores and the weighted final score."""

import pytest

from recommendation.scoring import (
    ScoringConfig,
    calculate_education_score,
    calculate_experience_score,
    calculate_final_score,
    calculate_location_score,
    calculate_salary_score,
    validate_weights,
)


@pytest.mark.parametrize(
    "candidate, required, expected",
    [
        (0, 0, 100.0),
        (0, 1, 75.0),
        (2, 1, 100.0),
        (5, 3, 100.0),
        (0, 4, 0.0),
        (1, 3, 50.0),
    ],
)
def test_experience_score(candidate, required, expected):
    assert calculate_experience_score(candidate, required) == pytest.approx(expected)


def test_experience_score_can_penalise_overqualification():
    config = ScoringConfig(experience_overqualified_penalty_per_year=10.0)
    assert calculate_experience_score(5, 3, config) == pytest.approx(80.0)


def test_education_score_levels():
    assert calculate_education_score("BTech CSE", "Bachelor") == 100.0
    assert calculate_education_score("MTech", "Bachelor") == 100.0
    assert calculate_education_score("Diploma", "Bachelor") == pytest.approx(65.0)
    assert calculate_education_score("Diploma", "Master") == pytest.approx(30.0)
    assert calculate_education_score("High School", "Master") == 0.0


def test_education_score_with_unknown_values():
    config = ScoringConfig()
    assert calculate_education_score("", "Bachelor") == config.education_unknown_score
    assert calculate_education_score("Bachelor", "") == 100.0


def test_location_score():
    assert calculate_location_score("Delhi", "Delhi") == 100.0
    assert calculate_location_score("Delhi", "Remote") == 100.0
    assert calculate_location_score("Delhi", "Mumbai") == ScoringConfig().location_mismatch_score
    assert calculate_location_score("", "Mumbai") == ScoringConfig().location_unknown_score


def test_salary_score():
    assert calculate_salary_score(500000, 600000) == 100.0
    assert calculate_salary_score(500000, 475000) == 100.0
    assert calculate_salary_score(500000, 250000) < 100.0
    assert calculate_salary_score(500000, 0) == 0.0
    assert calculate_salary_score(None, 500000) == ScoringConfig().salary_unknown_score


def test_final_score_is_weighted_combination():
    components = {
        "skill": 80.0,
        "similarity": 50.0,
        "experience": 100.0,
        "location": 100.0,
        "education": 100.0,
        "salary": 100.0,
    }
    weights = {
        "skill": 0.40,
        "similarity": 0.10,
        "experience": 0.20,
        "location": 0.10,
        "education": 0.10,
        "salary": 0.10,
    }
    assert calculate_final_score(components, weights) == pytest.approx(87.0)


def test_final_score_requires_all_components():
    with pytest.raises(KeyError):
        calculate_final_score({"skill": 100.0}, {"skill": 0.5, "experience": 0.5})


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        validate_weights({"skill": 0.5, "experience": 0.2})
    with pytest.raises(ValueError):
        ScoringConfig(weights={"skill": 0.9, "experience": 0.2})


def test_custom_weights_change_the_result():
    components = {"skill": 100.0, "experience": 0.0}
    assert calculate_final_score(components, {"skill": 0.9, "experience": 0.1}) == pytest.approx(90.0)
    assert calculate_final_score(components, {"skill": 0.1, "experience": 0.9}) == pytest.approx(10.0)
