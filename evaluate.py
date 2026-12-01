"""Compare similarity-only retrieval with the lexical evidence answerability gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from answerability import assess_answerability
from rag_pipeline import (
    DEFAULT_ANSWERABILITY_THRESHOLD,
    DEFAULT_DB_DIR,
    DEFAULT_DOCS_DIR,
    DEFAULT_RELEVANCE_THRESHOLD,
    open_collection,
    retrieve,
    sync_documents,
)

EVALUATION_FILE = Path(__file__).resolve().parent / "evaluation.json"


def _matches(hit: dict[str, Any], expected: dict[str, str]) -> bool:
    return (
        hit["metadata"].get("source") == expected["source"]
        and expected["contains"].casefold() in hit["text"].casefold()
    )


def _classification_metrics(examples: list[dict[str, Any]], predictions: list[bool]) -> dict[str, Any]:
    labels = [bool(item["answerable"]) for item in examples]
    tp = sum(label and pred for label, pred in zip(labels, predictions))
    tn = sum(not label and not pred for label, pred in zip(labels, predictions))
    fp = sum(not label and pred for label, pred in zip(labels, predictions))
    fn = sum(label and not pred for label, pred in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(labels) if labels else 0.0,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "false_accepts": [item["question"] for item, label, pred in zip(examples, labels, predictions) if not label and pred],
        "false_rejections": [item["question"] for item, label, pred in zip(examples, labels, predictions) if label and not pred],
    }


def _filter_hits(hits: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    return [hit for hit in hits if hit["score"] >= threshold]


def _evaluate(
    examples: list[dict[str, Any]],
    raw_hits: list[list[dict[str, Any]]],
    corpus_documents: list[str],
    retrieval_threshold: float,
    answerability_threshold: float,
) -> dict[str, Any]:
    filtered = [_filter_hits(hits, retrieval_threshold) for hits in raw_hits]
    retrieval_cases = [
        (item, hits) for item, hits in zip(examples, filtered) if item["expected_chunks"]
    ]
    hit_flags: list[bool] = []
    recall_values: list[float] = []
    retrieval_failures: list[str] = []
    for item, hits in retrieval_cases:
        found_count = sum(
            any(_matches(hit, label) for hit in hits)
            for label in item["expected_chunks"]
        )
        hit_flags.append(found_count > 0)
        recall_values.append(found_count / len(item["expected_chunks"]))
        if found_count == 0:
            retrieval_failures.append(item["question"])

    out_of_domain = [
        (item, hits) for item, hits in zip(examples, filtered) if not item["expected_chunks"]
    ]
    retrieval_false_positives = [
        {"question": item["question"], "sources": [hit["metadata"]["source"] for hit in hits]}
        for item, hits in out_of_domain if hits
    ]

    gate_results = [
        assess_answerability(
            item["question"], hits, corpus_documents,
            minimum_coverage=answerability_threshold,
        )
        for item, hits in zip(examples, filtered)
    ]
    threshold_only_predictions = [bool(hits) for hits in filtered]
    evidence_gate_predictions = [result["answerable"] for result in gate_results]

    return {
        "retrieval": {
            "similarity_threshold": retrieval_threshold,
            "top_k": 3,
            "labeled_retrievable_questions": len(retrieval_cases),
            "hit_rate_at_3": sum(hit_flags) / len(hit_flags) if hit_flags else 0.0,
            "recall_at_3": sum(recall_values) / len(recall_values) if recall_values else 0.0,
            "retrieval_failure_count": len(retrieval_failures),
            "retrieval_failures": retrieval_failures,
            "out_of_domain_false_positives": retrieval_false_positives,
        },
        "answerability": {
            "labeled_answerable": sum(bool(item["answerable"]) for item in examples),
            "labeled_unanswerable": sum(not bool(item["answerable"]) for item in examples),
            "threshold_only_any_hit": _classification_metrics(examples, threshold_only_predictions),
            "evidence_gate": {
                "minimum_query_coverage": answerability_threshold,
                "method": "query-term coverage over retrieved chunks plus rejection of concepts absent from the whole corpus",
                **_classification_metrics(examples, evidence_gate_predictions),
            },
            "gate_details": [
                {
                    "question": item["question"],
                    "label_answerable": item["answerable"],
                    **result,
                }
                for item, result in zip(examples, gate_results)
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=DEFAULT_RELEVANCE_THRESHOLD,
                        help="cosine similarity threshold (default: configured RAG threshold)")
    parser.add_argument("--answerability-threshold", type=float,
                        default=DEFAULT_ANSWERABILITY_THRESHOLD,
                        help="query-term coverage floor (default: configured answerability threshold)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_DIR, help="persistent Chroma directory")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR, help="document directory")
    args = parser.parse_args()

    examples = json.loads(EVALUATION_FILE.read_text(encoding="utf-8"))
    collection = open_collection(args.db)
    chunk_count = sync_documents(collection, args.docs)
    corpus_documents = collection.get(include=["documents"]).get("documents", []) or []
    print(f"Indexed {chunk_count} chunks from {args.docs}")

    # Make one Chroma query per case, then reuse its ordered results for the
    # threshold-only and evidence-gate comparisons.
    raw_hits = [retrieve(collection, item["question"], top_k=3, relevance_threshold=-1)
                for item in examples]
    result = _evaluate(
        examples, raw_hits, corpus_documents, args.threshold, args.answerability_threshold
    )
    result["evaluation_questions"] = len(examples)
    result["categories"] = sorted({item["category"] for item in examples})
    result["embedding_model"] = "sentence-transformers/all-MiniLM-L6-v2"
    result["note"] = "Metrics are on a small hand-labeled development set; both cutoffs are configurable and not production guarantees."
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
