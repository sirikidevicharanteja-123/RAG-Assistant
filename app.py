"""FastAPI service for locally indexed, context-grounded document Q&A."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_pipeline import (
    DEFAULT_DOCS_DIR,
    DEFAULT_ANSWERABILITY_THRESHOLD,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TOP_K,
    MissingAPIKeyError,
    answer_question,
    open_collection,
    sync_documents,
)


@lru_cache(maxsize=1)
def get_collection():
    collection = open_collection()
    sync_documents(collection, DEFAULT_DOCS_DIR)
    return collection


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    relevance_threshold: float = Field(default=DEFAULT_RELEVANCE_THRESHOLD, ge=-1, le=1)
    answerability_threshold: float = Field(default=DEFAULT_ANSWERABILITY_THRESHOLD, ge=0, le=1)


api = FastAPI(title="Grounded RAG and LangGraph Demo", version="2.0.0")


@api.get("/health")
def health() -> dict[str, str | int]:
    try:
        collection = get_collection()
        count = collection.count()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Index unavailable: {type(exc).__name__}.") from exc
    return {"status": "ok", "indexed_chunks": count, "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"}


@api.post("/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    try:
        return answer_question(
            get_collection(), request.question, request.top_k, request.relevance_threshold,
            request.answerability_threshold,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG request failed: {type(exc).__name__}.") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:api", host="127.0.0.1", port=8000, reload=True)
