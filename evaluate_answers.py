"""Generate answers for a small set of cases for human rubric review.

This is separate from retrieval metrics: it does not claim an automatic answer
quality score. Reviewers compare output with each reference and criterion.
"""
from __future__ import annotations

import json
from pathlib import Path

from rag_pipeline import (
    DEFAULT_DOCS_DIR,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TOP_K,
    answer_question,
    open_collection,
    sync_documents,
)

ROOT = Path(__file__).resolve().parent


def main() -> None:
    collection = open_collection()
    sync_documents(collection, DEFAULT_DOCS_DIR)
    cases = json.loads((ROOT / "answer_evaluation.json").read_text(encoding="utf-8"))
    for index, case in enumerate(cases, start=1):
        result = answer_question(
            collection,
            case["question"],
            top_k=DEFAULT_TOP_K,
            relevance_threshold=DEFAULT_RELEVANCE_THRESHOLD,
        )
        print(f"\n[{index}/{len(cases)}] {case['question']}")
        print(f"Answer: {result['answer']}")
        print(f"Expected: {case['expected_answer']}")
        print(f"Sources: {[source['metadata']['source'] for source in result['sources']]}")
        print(f"Manual criteria: {'; '.join(case['review_criteria'])}")


if __name__ == "__main__":
    main()
