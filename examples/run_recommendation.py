"""Demo: load the sample dataset and print the top job recommendations.

Run from the repository root::

    python examples/run_recommendation.py
    python examples/run_recommendation.py --top-n 3 --jobs data/jobs.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recommendation.preprocessing import load_jobs
from recommendation.recommender import recommend_jobs

CANDIDATE: dict[str, Any] = {
    "skills": ["Python", "SQL", "Pandas"],
    "education": "BTech CSE",
    "experience": 0,
    "location": "Delhi",
    "salary_preference": 500000,
    "summary": "Fresher interested in data analysis and reporting with Python and SQL.",
}


def parse_args() -> argparse.Namespace:
    """Parse command line options for the demo script."""
    parser = argparse.ArgumentParser(description="Run the job recommendation demo.")
    parser.add_argument(
        "--jobs",
        type=Path,
        default=REPO_ROOT / "data" / "jobs.csv",
        help="Path to the jobs CSV dataset.",
    )
    parser.add_argument("--top-n", type=int, default=5, help="Number of jobs to show.")
    return parser.parse_args()


def print_recommendations(candidate: dict[str, Any], results: list[dict[str, Any]]) -> None:
    """Print the candidate profile and the ranked recommendations."""
    print("Candidate:")
    print(f"  Skills: {', '.join(candidate['skills'])}")
    print(f"  Experience: {candidate['experience']}")
    print(f"  Location: {candidate['location']}")
    print()
    print("TOP RECOMMENDATIONS")
    print("-------------------")
    if not results:
        print("No jobs to recommend.")
        return
    for rank, result in enumerate(results, start=1):
        components = ", ".join(
            f"{name}={score:.1f}" for name, score in result["component_scores"].items()
        )
        print(f"\n{rank}. {result['job_title']} ({result['job_id']})")
        print(f"   Score: {result['final_score']:.1f}")
        print(f"   Matched: {', '.join(result['matched_skills']) or '-'}")
        print(f"   Missing: {', '.join(result['missing_skills']) or '-'}")
        print(f"   Breakdown: {components}")


def main() -> None:
    """Load jobs, run the recommender and print a readable report."""
    args = parse_args()
    jobs = load_jobs(args.jobs)
    results = recommend_jobs(candidate=CANDIDATE, jobs=jobs, top_n=args.top_n)
    print_recommendations(CANDIDATE, results)


if __name__ == "__main__":
    main()
