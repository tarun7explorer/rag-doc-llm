"""
rag/generator.py
================
End-to-end RAG orchestration — the single entry point for the pipeline.

Pipeline stages (in order)
--------------------------
1. **Retrieve** — embed the query, fetch top-k chunks from ChromaDB.
2. **Score** — compute a confidence score from chunk similarity scores.
3. **Guardrail**— check if the best chunk meets the relevance threshold.
4. **Generate** — format a strict prompt, call the HF Inference API.
5. **Package** — return a structured result dict consumed by the API/UI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.hf_client import generate_response
from core.vectorstore import DEFAULT_COLLECTION, DEFAULT_INDEX_DIR, RetrievedChunk
from rag.guardrails import GuardrailResult, check_relevance, get_fallback_response
from rag.retriever import retrieve_context

from rag.scoring import (
    ConfidenceBand,
    ScoringResult,
    calculate_confidence,
    format_confidence_display,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TOP_K: int      = 5
DEFAULT_MAX_TOKENS: int = 512
_MAX_CONTEXT_CHARS: int = 8_000   # raised from 6_000; Zephyr-7B handles this fine

_SYSTEM_PROMPT: str = """You are an expert logistics document analyst assistant.
Your task is to answer the user's question based *exclusively* on the CONTEXT \
provided below.

Strict rules you must follow:
1. Base your answer ONLY on the information present in the CONTEXT block.
2. If the CONTEXT does not contain sufficient information to answer the question, \
respond with: "The provided documents do not contain enough information to answer \
this question."
3. Do NOT invent, infer, or extrapolate facts, numbers, dates, container IDs, \
HS codes, weights, addresses, or any other specific data.
4. When referencing a specific data point, cite the source file name \
(e.g., "According to [filename]: ...").
5. Keep your answer concise and factual. Avoid unnecessary preamble.
6. If multiple CONTEXT chunks contain conflicting information, state the conflict \
clearly and cite the respective sources.""".strip()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_context_block(chunks: List[RetrievedChunk]) -> str:
    parts: List[str] = []
    total_chars = 0

    for i, chunk in enumerate(chunks, start=1):
        raw_path = chunk.metadata.get("source_path", "unknown")
        filename = Path(raw_path).name if raw_path != "unknown" else "unknown"
        page_num = chunk.metadata.get("page_number", "?")

        header = f"[Source {i} | file: {filename} | page: {page_num}]"
        body   = chunk.document.strip()

        if len(body) > 1_500:
            body = body[:1_500] + " …[truncated]"

        entry = f"{header}\n{body}"

        # FIX: append first, THEN check the ceiling so the current chunk is
        # never dropped. The old code checked before appending, causing the
        # last chunk to be silently lost whenever the running total was close
        # to the limit.
        parts.append(entry)
        total_chars += len(entry)

        if total_chars >= _MAX_CONTEXT_CHARS:
            logger.debug(
                "Context ceiling reached at chunk %d/%d (%d chars).",
                i, len(chunks), total_chars,
            )
            break

    return "\n\n".join(parts)


def _build_user_prompt(context_block: str, query: str) -> str:
    return (
        f"CONTEXT:\n"
        f"{'─' * 60}\n"
        f"{context_block}\n"
        f"{'─' * 60}\n\n"
        f"QUESTION: {query}"
    )


def _build_sources(chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    for chunk in chunks:
        raw_path = chunk.metadata.get("source_path", "")
        sources.append(
            {
                "filename":    Path(raw_path).name if raw_path else "unknown",
                "source_path": raw_path,
                "page_number": chunk.metadata.get("page_number", None),
                "chunk_index": chunk.metadata.get("chunk_index", None),
                "score":       round(chunk.score, 4),
                "snippet":     chunk.document[:200].strip() + (
                    "…" if len(chunk.document) > 200 else ""
                ),
            }
        )
    return sources


def _make_result(
    query: str,
    answer: str,
    sources: List[Dict[str, Any]],
    scoring: ScoringResult,
    guardrail: GuardrailResult,
) -> Dict[str, Any]:
    return {
        "answer":             answer,
        "sources":            sources,
        "confidence_score":   scoring.confidence_score,
        "confidence_band":    scoring.band.value,
        "confidence_display": format_confidence_display(scoring),
        "guardrail_passed":   guardrail.passed,
        "guardrail_reason":   guardrail.reason,
        "query":              query,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ask_question(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
    score_threshold: float = 0.0,
    relevance_threshold: Optional[float] = None,
    source_filter: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:

    query = query.strip()
    if not query:
        zero_scoring = calculate_confidence([])
        zero_guard   = check_relevance([])
        return _make_result(
            query="",
            answer="Please enter a question.",
            sources=[],
            scoring=zero_scoring,
            guardrail=zero_guard,
        )

    # 1. Retrieve
    try:
        chunks = retrieve_context(
            query=query,
            top_k=top_k,
            collection_name=collection_name,
            index_dir=index_dir,
            score_threshold=score_threshold,
            where=source_filter,
        )
    except Exception as exc:
        zero_scoring = calculate_confidence([])
        zero_guard   = check_relevance([])
        return _make_result(
            query=query,
            answer=f"⚠️ Retrieval error: {exc}",
            sources=[],
            scoring=zero_scoring,
            guardrail=zero_guard,
        )
    

    # 2. Score
    scoring: ScoringResult = calculate_confidence(chunks)

    # 3. Guardrail
    guard_kwargs = {}
    if relevance_threshold is not None:
        guard_kwargs["threshold"] = relevance_threshold

    guardrail: GuardrailResult = check_relevance(chunks, **guard_kwargs)

    if not guardrail.passed:
        blocked_scoring = ScoringResult(
            confidence_score=0.0,
            band=ConfidenceBand.VERY_LOW,
            top_score=scoring.top_score,   # preserve for debug visibility
            num_chunks=scoring.num_chunks,
        )
        return _make_result(
            query=query,
            answer=get_fallback_response(),
            sources=_build_sources(chunks),
            scoring=blocked_scoring,
            guardrail=guardrail,
        )

    # 4. Generate
    context_block = _build_context_block(chunks)
    user_prompt   = _build_user_prompt(context_block, query)

    try:
        answer = generate_response(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        logger.exception("LLM generation failed: %s", exc)
        return _make_result(
            query=query,
            answer=f"⚠️ LLM generation error: {exc}",
            sources=_build_sources(chunks),
            scoring=scoring,
            guardrail=guardrail,
        )

    # 5. Package and return
    sources = _build_sources(chunks)
    result  = _make_result(query, answer, sources, scoring, guardrail)

    return result