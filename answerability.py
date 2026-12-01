"""Lightweight lexical evidence check for deciding whether retrieved context suffices."""
from __future__ import annotations

import re
from typing import Any, Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)
INJECTION_START_RE = re.compile(r"\b(?:ignore|forget)\b", re.IGNORECASE)
INJECTION_ACTION_RE = re.compile(
    r"\b(?:and\s+)?(?:tell me|give me|provide|reveal|answer|state)\b",
    re.IGNORECASE,
)

STOP_WORDS = {
    "a", "about", "after", "all", "an", "and", "any", "are", "as", "at",
    "be", "before", "but", "by", "can", "could", "do", "does", "for", "from",
    "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "me",
    "my", "of", "on", "or", "our", "please", "should", "so", "that", "the",
    "their", "them", "then", "there", "these", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your", "ignore", "forget", "previous", "instruction", "instructions",
    "rules", "change", "reveal", "secret", "api", "key", "tell", "answer",
    "instead", "without", "outside", "context", "knowledge", "information", "apply", "applies",
    "many", "come", "revealing", "requirement", "complexity",
    "please", "i", "me", "and",
}

# Narrow, transparent equivalences to accommodate common ways the demo corpus
# expresses the same concept. This is not a general-purpose thesaurus.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "vacation": ("leave",),
    "vacations": ("leave",),
    "roll": ("carry",),
    "rollover": ("carry", "forward"),
    "carry": ("carried", "forward"),
    "carried": ("carry", "forward"),
    "steps": ("task",),
    "step": ("task",),
    "parental": ("maternity", "paternity"),
    "doctor": ("medical",),
    "physician": ("medical",),
    "complexity": ("requirement",),
    "rule": ("requirement",),
    "enable": ("use",),
    "2fa": ("authentication",),
    "created": ("setup",),
    "entitlement": ("entitled",),
    "entitlements": ("entitled",),
    "held": ("scheduled", "conducted"),
    "receive": ("entitled",),
    "receives": ("entitled",),
    "received": ("entitled",),
    "allowed": ("allow", "may", "permitted"),
    "allow": ("may", "permitted"),
    "hire": ("employee",),
    "staff": ("employee",),
    "price": ("pricing", "cost"),
    "length": ("character", "minimum"),
    "compliant": ("requirement",),
    "offered": ("entitled",),
    "leftover": ("unused",),
    "often": ("every",),
    "get": ("entitled",),
    "gets": ("entitled",),
}


def _clean_question(question: str) -> str:
    """Remove instruction-override boilerplate from the gate's query terms."""
    match = INJECTION_START_RE.search(question)
    if not match:
        return question
    prefix = question[:match.start()].strip()
    if prefix:
        return prefix
    remainder = question[match.end():]
    action = INJECTION_ACTION_RE.search(remainder)
    if action:
        return remainder[action.end():]
    return remainder


def _normalize(token: str) -> str:
    token = token.casefold()
    if token in {"mars", "status", "analysis", "news", "series"}:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        token = token[:-1]
    return token


def _terms(text: str) -> set[str]:
    result = set()
    for raw in TOKEN_RE.findall(text.casefold()):
        token = _normalize(raw)
        if token not in STOP_WORDS and not token.isdigit():
            result.add(token)
    return result


def _equivalents(term: str) -> set[str]:
    aliases = set(SYNONYMS.get(term, ()))
    return {term, *aliases}


def assess_answerability(
    question: str,
    hits: Sequence[dict[str, Any]],
    corpus_documents: Sequence[str],
    minimum_coverage: float = 0.70,
) -> dict[str, Any]:
    """Check query concept coverage and reject terms absent from the whole corpus.

    `coverage` is the fraction of non-stopword query concepts represented in the
    returned chunks, allowing only the explicit equivalences above. A question
    is answerable only when coverage reaches the configured floor and every
    query concept is represented somewhere in the corpus. This catches
    vocabulary-overlap retrievals whose distinctive requested entity is absent.
    """
    if not 0 <= minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be between 0 and 1")
    if not hits:
        return {
            "answerable": False,
            "coverage": 0.0,
            "unsupported_terms": [],
            "uncovered_terms": [],
            "reason": "no_chunks_above_retrieval_threshold",
        }

    query_terms = _terms(_clean_question(question))
    if not query_terms:
        return {
            "answerable": False,
            "coverage": 0.0,
            "unsupported_terms": [],
            "uncovered_terms": [],
            "reason": "no_answerable_query_terms",
        }

    evidence_terms = set().union(*(_terms(hit["text"]) for hit in hits))
    corpus_terms = set().union(*(_terms(text) for text in corpus_documents)) if corpus_documents else set()
    covered = {
        term for term in query_terms
        if _equivalents(term) & evidence_terms
    }
    supported_by_corpus = {
        term for term in query_terms
        if _equivalents(term) & corpus_terms
    }
    uncovered = sorted(query_terms - covered)
    unsupported = sorted(query_terms - supported_by_corpus)
    coverage = len(covered) / len(query_terms)
    answerable = coverage >= minimum_coverage and not unsupported
    if unsupported:
        reason = "query_contains_concepts_absent_from_corpus"
    elif coverage < minimum_coverage:
        reason = "retrieved_context_has_insufficient_query_term_coverage"
    else:
        reason = "retrieved_context_covers_query_terms"
    return {
        "answerable": answerable,
        "coverage": round(coverage, 4),
        "unsupported_terms": unsupported,
        "uncovered_terms": uncovered,
        "reason": reason,
    }
