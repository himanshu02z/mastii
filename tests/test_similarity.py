"""Tests for the TF-IDF cosine similarity baseline."""

import pytest

from recommendation.similarity import (
    calculate_text_similarities,
    calculate_text_similarity,
)

CANDIDATE_TEXT = "python sql pandas data analysis reporting"


def test_similar_text_scores_higher_than_unrelated_text():
    related = calculate_text_similarity(CANDIDATE_TEXT, "analyze data using python sql and pandas")
    unrelated = calculate_text_similarity(CANDIDATE_TEXT, "cook italian pasta in a restaurant kitchen")
    assert related > unrelated


def test_scores_are_within_zero_to_hundred():
    score = calculate_text_similarity(CANDIDATE_TEXT, "python sql pandas")
    assert 0.0 <= score <= 100.0


def test_empty_text_is_handled_safely():
    assert calculate_text_similarity("", "python sql") == 0.0
    assert calculate_text_similarity("python sql", "") == pytest.approx(0.0)


def test_batch_similarity_matches_length_and_ordering():
    scores = calculate_text_similarities(
        CANDIDATE_TEXT,
        ["python sql pandas dashboards", "kubernetes docker linux clusters"],
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]


def test_batch_similarity_with_no_jobs():
    assert calculate_text_similarities(CANDIDATE_TEXT, []) == []
