"""TF-IDF + cosine similarity between candidate text and job text."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _vectorizer() -> TfidfVectorizer:
    """Return the shared TF-IDF configuration (unigrams + bigrams)."""
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")


def calculate_text_similarity(candidate_text: str, job_text: str) -> float:
    """Cosine similarity between two texts, scaled to 0-100.

    Empty or vocabulary-less input yields ``0.0`` instead of raising.
    """
    scores = calculate_text_similarities(candidate_text, [job_text])
    return scores[0]


def calculate_text_similarities(
    candidate_text: str, job_texts: Sequence[str]
) -> list[float]:
    """Similarity of ``candidate_text`` against each job text, scaled to 0-100.

    Fitting the vectorizer once over the whole corpus keeps the IDF statistics
    consistent across jobs, which makes the resulting ranking comparable.
    """
    if not job_texts:
        return []
    candidate = (candidate_text or "").strip()
    if not candidate:
        return [0.0] * len(job_texts)

    corpus = [candidate, *[text or "" for text in job_texts]]
    try:
        matrix = _vectorizer().fit_transform(corpus)
    except ValueError:
        # Raised when the corpus has no usable vocabulary (e.g. only stopwords).
        return [0.0] * len(job_texts)

    similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    return [round(float(value) * 100.0, 4) for value in similarities]
