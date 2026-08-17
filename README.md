# AI Job Recommendation System — Member 2 (ML / Recommendation Engine)

This module is the **data/logic driven recommendation engine**. It takes a candidate
profile plus a job dataset and returns ranked jobs with match scores, matched skills,
missing skills and a per-component score breakdown.

No LLM is involved in ranking. The engine is deterministic and interpretable: skill
matching, TF-IDF/cosine text similarity and simple rule-based component scores.
The LLM layer (explanations, learning roadmap) is another member's work and consumes
the structured output of this module.

## 1. What this module does

| Stage | File |
| --- | --- |
| Data models (candidate, job, recommendation) | `recommendation/models.py` |
| CSV loading, cleaning, text and skill normalization | `recommendation/preprocessing.py` |
| Matched/missing skills, basic and weighted skill score | `recommendation/skill_matching.py` |
| TF-IDF + cosine similarity | `recommendation/similarity.py` |
| Experience / education / location / salary scores + weighted final score | `recommendation/scoring.py` |
| Public API: `recommend_jobs(...)` | `recommendation/recommender.py` |

## 2. Architecture

```
Candidate Profile
       ↓
Preprocessing (clean data, normalize skills/aliases)
       ↓
Skill Matching (matched / missing, weighted skill score)
       ↓
TF-IDF / Cosine Similarity (candidate text vs job text)
       ↓
Component Scores (skill, similarity, experience, education, location, salary)
       ↓
Weighted Final Score (0-100, configurable weights)
       ↓
Ranking (deterministic sort)
       ↓
Top-N Jobs + Skill Gaps
```

## 3. Environment setup

Python 3.10+ (3.12 recommended; the code is tested on 3.10 as well).

**Windows**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: `pandas`, `numpy`, `scikit-learn`, `pytest`. The `.venv/` directory is
git-ignored and must not be committed.

## 4. Run the example

```bash
python examples/run_recommendation.py
python examples/run_recommendation.py --jobs data/jobs.csv --top-n 3
```

Sample output:

```
Candidate:
  Skills: Python, SQL, Pandas
  Experience: 0
  Location: Delhi

TOP RECOMMENDATIONS
-------------------

1. Data Analyst (J001)
   Score: 71.7
   Matched: python, sql
   Missing: excel, power bi
   Breakdown: skill=50.0, similarity=17.0, experience=100.0, location=100.0, education=100.0, salary=100.0
```

## 5. Run the tests

```bash
pytest
```

## 6. Dataset schema (`data/jobs.csv`)

The CSV is **small synthetic demo data created for development — it is not real
job-market data.** Required columns:

| Column | Type | Notes |
| --- | --- | --- |
| `job_id` | string | Unique, non-empty; duplicates are dropped |
| `job_title` | string | Display title |
| `skills` | string | Comma separated, e.g. `Python, SQL, Excel` |
| `experience_required` | number | Years; blank/invalid becomes `0` |
| `education_required` | string | e.g. `Bachelor`, `Master`; blank means "no requirement" |
| `location` | string | City, or `Remote` |
| `salary` | number | Annual; blank means unknown |
| `description` | string | Free text used for TF-IDF |

Optional per-job field (dict input only, not CSV): `skill_weights`, e.g.
`{"python": 0.6, "sql": 0.4}`.

## 7. Candidate schema

```python
candidate = {
    "skills": ["Python", "SQL", "Pandas"],  # list[str]
    "education": "BTech CSE",               # free text
    "experience": 0,                        # years
    "location": "Delhi",                    # city or "Remote"
    "salary_preference": 500000,            # optional
    "summary": "Fresher interested in data analysis.",  # optional, used by TF-IDF
}
```

## 8. Skill normalization

`normalize_skill()` lowercases, trims whitespace/punctuation and applies a configurable
alias table (`DEFAULT_SKILL_ALIASES`), so `" PY "`, `"PYTHON"` and `"Python Programming"`
all become `python`. `normalize_skill_list()` accepts a list or a comma-separated string
and returns a de-duplicated `set[str]`. Pass `aliases=` to override the table.

## 9. Baseline skill matching

```
basic skill score = matched required skills / required skills × 100
```

`get_matched_skills()` and `get_missing_skills()` return sorted normalized lists.
A job with no listed skills scores `0` instead of dividing by zero.

## 10. Weighted skill matching

Some skills matter more than others, so each required skill can carry a weight:

```
weighted skill score = Σ weight(matched skills) / Σ weight(required skills) × 100
```

Weights come from the job's `skill_weights`; unlisted skills use
`ScoringConfig.default_skill_weight` (1.0), so an empty weight map reproduces the basic
score exactly. Example: with `{"python": 0.45, "machine learning": 0.45, "git": 0.10}`,
a candidate who knows only Git scores 10, while one who knows Python + ML scores 90.
These numbers are illustrative, not a final project decision.

## 11. TF-IDF and cosine similarity

`recommendation/similarity.py` fits a scikit-learn `TfidfVectorizer` (unigrams+bigrams,
English stop words, sublinear TF) over the candidate text and all job texts at once so
the IDF statistics — and therefore the resulting scores — are comparable across jobs.
`cosine_similarity` is then scaled to 0-100. Empty text safely yields `0.0`.
This is an interpretable NLP baseline: no neural network is trained.

## 12. Component scores

All components return 0-100 and are configurable via `ScoringConfig`.

- **Experience** — meeting/exceeding the requirement scores 100; each missing year costs
  `experience_penalty_per_year` (default 25), floored at 0. Over-qualification is not
  penalised unless `experience_overqualified_penalty_per_year` is set. (0 vs 0 → 100,
  0 vs 1 → 75, 2 vs 1 → 100, 5 vs 3 → 100.)
- **Education** — free text is mapped onto ordered levels
  (`none < high school < diploma < bachelor < master < phd`) with an alias table
  (`BTech → bachelor`). Meeting/exceeding → 100, each level short costs 35, unknown
  candidate education → 60, no stated requirement → 100.
- **Location** — exact match or a remote job/preference → 100; unknown → 60;
  different city → 40.
- **Salary** — offer ≥ preference (within `salary_shortfall_tolerance`, default 10%)
  → 100, otherwise it decays linearly with the shortfall; unknown → 60. Salary is one
  optional preference factor, not a measure of job suitability.

## 13. Final score and ranking

```python
weights = {
    "skill": 0.40, "similarity": 0.10, "experience": 0.20,
    "location": 0.10, "salary": 0.10, "education": 0.10,
}
final_score = Σ (component_score × weight)   # 0-100
```

The design document's illustrative "50% skill" budget is split into exact skill match
(40%) and TF-IDF similarity (10%) so both stay visible while tuning. Weights are
validated to sum to 1.0 and can be changed without touching the algorithm:

```python
from recommendation.scoring import ScoringConfig
config = ScoringConfig(weights={"skill": 0.6, "similarity": 0.1, "experience": 0.1,
                                "location": 0.1, "salary": 0.05, "education": 0.05})
```

Ranking is deterministic: final score desc, then matched-skill count desc, then job
title, then job id.

## 14. Skill-gap analysis

Every recommendation exposes `matched_skills` and `missing_skills` (normalized, sorted).
The missing skills are the hand-off point for the LLM layer (explanations, learning
roadmap) — that layer is **not** implemented here.

## 15. Integration interface for the backend developer

```python
from recommendation.preprocessing import load_jobs
from recommendation.recommender import recommend_jobs

jobs = load_jobs("data/jobs.csv")          # or pass a list[dict] from the database
results = recommend_jobs(candidate=candidate, jobs=jobs, top_n=5)
```

`jobs` accepts either dicts (JSON from the API/DB) or `Job` objects. The return value is
a plain `list[dict]` of JSON-safe types only (str/float/list/dict/None) — no NumPy or
Pandas objects:

```json
{
  "job_id": "J001",
  "job_title": "Data Analyst",
  "final_score": 71.7,
  "component_scores": {"skill": 50.0, "similarity": 17.0, "experience": 100.0,
                       "location": 100.0, "education": 100.0, "salary": 100.0},
  "matched_skills": ["python", "sql"],
  "missing_skills": ["excel", "power bi"]
}
```

Errors are explicit: `FileNotFoundError`/`DatasetError` for dataset problems,
`ValueError` for a job without `job_id` or invalid weights, `TypeError` for malformed
candidate/job records.

**Interface decisions that affect other members** (please confirm before the backend is
built): the candidate/job field names above, the skills field being comma-separated in
CSV, and the response shape shown here.

## 16. Known limitations

- Skill matching is exact-after-normalization; there is no semantic/embedding matching,
  so an unknown alias is treated as a different skill.
- TF-IDF is lexical: synonyms and paraphrases score low.
- Education/location/salary rules are simple heuristics, not learned from data.
- Weights are hand-set, not tuned against labelled outcomes.
- The bundled dataset is synthetic demo data for development only.

## 17. Possible future improvements

- Alias learning or embedding-based skill similarity (e.g. sentence transformers).
- Learning-to-rank once real click/apply feedback exists.
- Location hierarchies (city → state → country) and hybrid/remote policies.
- Caching the TF-IDF vectorizer for large datasets.

## 18. Git workflow

```bash
git status
git checkout -b member2-recommendation
git add .
git commit -m "Build ML recommendation engine"
git push -u origin member2-recommendation
```

Work stays inside `recommendation/`, `data/`, `tests/` and `examples/`; nothing is merged
into `main` directly.
