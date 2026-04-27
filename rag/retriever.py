"""
rag/retriever.py
================
Retrieval layer for the RAG pipeline.

Responsibilities
----------------
1. Accept a raw natural-language query string.
2. Embed it with the local ``all-MiniLM-L6-v2`` model (zero API calls).
3. Query the ChromaDB collection for the top-k most similar chunks.
4. Return an ordered list of ``RetrievedChunk`` objects ready for the
   scoring and generation stages.

This module is intentionally thin — it owns *only* the embedding + lookup
step.  Scoring, guardrails, and prompt formatting live in their own modules
so each concern can be tested and tuned independently.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from core.embeddings import embed_query
from core.vectorstore import (
    DEFAULT_COLLECTION,
    DEFAULT_INDEX_DIR,
    RetrievedChunk,
    query_collection,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve_context(
    query: str,
    top_k: int = 5,
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
    score_threshold: float = 0.0,
    where: Optional[Dict[str, Any]] = None,
) -> List[RetrievedChunk]:
    """
    Embed *query* and return the top-k most relevant chunks from the index.

    Parameters
    ----------
    query : str
        The user's natural-language question or search string.  Must be
        non-empty after stripping whitespace.
    top_k : int
        Maximum number of chunks to return.  Actual count may be lower if
        the collection has fewer documents or if ``score_threshold`` filters
        some results.  Default is 5.
    collection_name : str
        ChromaDB collection to search.  Defaults to the project-wide
        ``DEFAULT_COLLECTION`` constant from ``core.vectorstore``.
    index_dir : str
        Directory where the ChromaDB persistent files live.
    score_threshold : float
        Minimum similarity score (0.0–1.0) to include in results.  Useful
        for pre-filtering before the guardrails stage.  Default is 0.0
        (include everything — let guardrails decide).
    where : dict or None
        Optional ChromaDB metadata filter passed through to
        ``core.vectorstore.query_collection``.  Example:
        ``{"source_path": "/docs/customs_form.pdf"}`` restricts search to
        a single ingested file.

    Returns
    -------
    list[RetrievedChunk]
        Results ordered by descending similarity score (most relevant first).
        May be an empty list if the collection is empty or nothing passes
        the score threshold.

    Raises
    ------
    ValueError
        If ``query`` is empty or whitespace-only.
    RuntimeError
        If the embedding model cannot be loaded (propagated from
        ``core.embeddings.embed_query``).

    Notes
    -----
    The embedding step is the only computationally non-trivial part of this
    function — approximately 5–20 ms on CPU for a short query string.  The
    ChromaDB HNSW lookup is sub-millisecond for collections up to ~100 k docs.

    Examples
    --------
    >>> chunks = retrieve_context("What is the gross weight on BOL-2024-78923?")
    >>> for c in chunks:
    ...     print(c.score, c.metadata.get("source_path"), c.document[:60])
    """
    query = query.strip()
    if not query:
        raise ValueError(
            "retrieve_context() received an empty query string.  "
            "Provide a non-empty question or search phrase."
        )
    if top_k < 1:
        raise ValueError(f"top_k must be ≥ 1, got {top_k}.")

    logger.debug("Embedding query (%d chars): %r …", len(query), query[:80])
    query_vec = embed_query(query)

    logger.debug(
        "Querying collection '%s' for top-%d chunks (score_threshold=%.2f).",
        collection_name, top_k, score_threshold,
    )
    results: List[RetrievedChunk] = query_collection(
        query_embedding=query_vec,
        top_k=top_k,
        collection_name=collection_name,
        index_dir=index_dir,
        where=where,
        score_threshold=score_threshold,
    )

    logger.info(
        "retrieve_context: %d/%d result(s) returned for query %r.",
        len(results), top_k, query[:60],
    )
    return results