"""
rag/guardrails.py
=================
Hard-gate relevance check for the RAG pipeline.

Motivation
----------
Without a relevance gate, the LLM will attempt to answer *every* query —
even when no relevant logistics document has been indexed.  This produces
confident-sounding hallucinations that are worse than a clean "I don't know."

The guardrail answers one binary question before the LLM is ever called:

    "Is the best-matching document chunk similar enough to this query to
     justify sending it to the LLM as context?"

If the answer is **no**, the pipeline short-circuits and returns a
pre-defined fallback message, saving an API call and preventing hallucination.

Threshold calibration
---------------------
The ``RELEVANCE_THRESHOLD`` (default **0.45**) is the minimum similarity
score of the top-1 retrieved chunk required to proceed.  Values below this
are treated as "not found in documents."

Why 0.45 for logistics documents?
  * all-MiniLM-L6-v2 cosine similarity for semantically related sentences
    typically scores 0.55–0.95 on logistics vocabulary.
  * Completely unrelated queries (e.g. asking for a recipe when only shipping
    manifests are indexed) score 0.10–0.30.
  * The band 0.30–0.45 is "surface-level keyword overlap but not truly
    relevant" — better blocked than used as context.
  * At 0.45 the false-positive rate (legitimate queries blocked) is low for
    domain-specific corpora; tune upward (0.50–0.55) for stricter deployments.

The threshold is exposed as a module-level constant and can be overridden
at the call site or via an environment variable for deployment-specific tuning.

Architecture note
-----------------
``guardrails.py`` deliberately does **not** import ``scoring.py``.
The guardrail acts on the raw top-1 score; the confidence score (a softer,
aggregate measure) is computed separately for display purposes only.
Keeping these concerns decoupled makes each independently testable and allows
the thresholds to be tuned separately.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List

from core.vectorstore import RetrievedChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Minimum top-1 similarity score required to proceed with LLM generation.
#: Override by setting the ``RAG_RELEVANCE_THRESHOLD`` environment variable.
RELEVANCE_THRESHOLD: float = float(
    os.environ.get("RAG_RELEVANCE_THRESHOLD", "0.45")
)

#: Fallback message returned when no relevant context is found.
#: Plain text — the generator wraps it in the standard response dict.
FALLBACK_MESSAGE: str = (
    "I could not find relevant information in the indexed documents to answer "
    "your question. Please ensure the relevant document has been uploaded and "
    "processed, or rephrase your question."
)

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardrailResult:
    """
    Output of :func:`check_relevance`.

    Attributes
    ----------
    passed : bool
        ``True`` if the context is relevant enough to proceed to generation.
        ``False`` triggers the fallback response.
    top_score : float
        Similarity score of the best-matching chunk (0.0 if no chunks).
    threshold : float
        The threshold value that was applied.
    reason : str
        Human-readable explanation of the decision (useful for debug logs
        and the admin UI).
    """
    passed: bool
    top_score: float
    threshold: float
    reason: str

    def __str__(self) -> str:
        status = "PASS" if self.passed else "BLOCK"
        return (
            f"[{status}] top_score={self.top_score:.4f}, "
            f"threshold={self.threshold:.4f} — {self.reason}"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def check_relevance(
    chunks: List[RetrievedChunk],
    threshold: float = RELEVANCE_THRESHOLD,
) -> GuardrailResult:
    """
    Determine whether the retrieved chunks are relevant enough to use as
    LLM context.

    The decision is based exclusively on the **top-1 chunk score** — the
    single most-similar result.  Rationale: if even the best match is
    below the threshold, the entire context set is unlikely to be useful,
    and the lower-ranked chunks will only add noise.

    Parameters
    ----------
    chunks : list[RetrievedChunk]
        Ordered list from ``rag.retriever.retrieve_context`` (most relevant
        first).  An empty list always fails the guardrail.
    threshold : float
        Minimum acceptable top-1 score.  Defaults to ``RELEVANCE_THRESHOLD``
        (0.45), overridable via ``RAG_RELEVANCE_THRESHOLD`` environment
        variable.

    Returns
    -------
    GuardrailResult
        Frozen dataclass with ``passed``, ``top_score``, ``threshold``,
        and ``reason`` fields.

    Examples
    --------
    >>> from core.vectorstore import RetrievedChunk
    >>> good_chunks = [RetrievedChunk("a", "...", {}, 0.10, 0.95)]
    >>> check_relevance(good_chunks).passed
    True

    >>> poor_chunks = [RetrievedChunk("b", "...", {}, 1.50, 0.25)]
    >>> check_relevance(poor_chunks).passed
    False
    """
    # --- Guard: empty chunk list ---
    if not chunks:
        result = GuardrailResult(
            passed=False,
            top_score=0.0,
            threshold=threshold,
            reason=(
                "No chunks were retrieved — the index may be empty or the query "
                "did not match any documents."
            ),
        )
        logger.warning("Guardrail BLOCKED (empty chunk list): %s", result)
        return result

    top_score: float = chunks[0].score

    # --- Guard: top score below threshold ---
    if top_score < threshold:
        result = GuardrailResult(
            passed=False,
            top_score=round(top_score, 4),
            threshold=threshold,
            reason=(
                f"Top-1 similarity score {top_score:.4f} is below the "
                f"relevance threshold {threshold:.4f}.  The indexed documents "
                "do not appear to contain information relevant to this query."
            ),
        )
        logger.info("Guardrail BLOCKED: %s", result)
        return result

    # --- Pass ---
    result = GuardrailResult(
        passed=True,
        top_score=round(top_score, 4),
        threshold=threshold,
        reason=(
            f"Top-1 similarity score {top_score:.4f} meets the "
            f"relevance threshold {threshold:.4f}."
        ),
    )
    logger.debug("Guardrail PASSED: %s", result)
    return result


def is_relevant(
    chunks: List[RetrievedChunk],
    threshold: float = RELEVANCE_THRESHOLD,
) -> bool:
    """
    Convenience boolean shorthand for :func:`check_relevance`.

    Parameters
    ----------
    chunks : list[RetrievedChunk]
    threshold : float

    Returns
    -------
    bool
        ``True`` if the context passes the relevance gate.
    """
    return check_relevance(chunks, threshold).passed


def get_fallback_response() -> str:
    """
    Return the standardised "not found in documents" fallback message.

    Centralising this here means a single string change propagates to every
    caller (generator, API, UI).

    Returns
    -------
    str
    """
    return FALLBACK_MESSAGE