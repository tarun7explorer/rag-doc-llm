"""
rag/scoring.py
==============
Confidence scoring for the RAG pipeline.

Purpose
-------
Turn a list of ``RetrievedChunk`` objects (each carrying a ``.score``
in [0, 1]) into a single **confidence score** that represents how
confidently the retrieved context can answer the user's question.

This score is:
  * Returned to the caller in the ``ask_question`` response dict.
  * Displayed in the Gradio UI as a visual confidence indicator.
  * **Not** used for the hard "found / not found" gating decision —
    that lives in ``rag/guardrails.py`` to keep concerns separate.

Scoring algorithm
-----------------
A **rank-weighted mean** of the individual chunk similarity scores:

    weight_i = 1 / (rank + 1)      # rank 0 → weight 1.0, rank 1 → 0.5, …
    confidence = Σ(score_i × weight_i) / Σ(weight_i)

Rationale:
- The top-ranked chunk carries the most signal; lower-ranked chunks
  are progressively discounted rather than ignored entirely.
- It degrades gracefully: with a single chunk, confidence == that
  chunk's score.  With many chunks, poor lower-ranked ones pull the
  score down but cannot dominate.
- It is interpretable: a confidence of 0.85 means the weighted-average
  relevance of the retrieved context is 85 %.

Calibrated band labels (for UI display):
  ≥ 0.75 → HIGH    (answer is almost certainly grounded in the docs)
  ≥ 0.50 → MEDIUM  (answer is probably grounded; minor hallucination risk)
  ≥ 0.25 → LOW     (context is weak; answer should be treated with caution)
  < 0.25 → VERY LOW (guardrail should have blocked; treat answer as fallback)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import List

from core.vectorstore import RetrievedChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Confidence band constants
# ---------------------------------------------------------------------------

HIGH_THRESHOLD: float   = 0.75
MEDIUM_THRESHOLD: float = 0.50
LOW_THRESHOLD: float    = 0.25


class ConfidenceBand(str, Enum):
    """Human-readable label for a confidence score range."""
    HIGH      = "HIGH"
    MEDIUM    = "MEDIUM"
    LOW       = "LOW"
    VERY_LOW  = "VERY LOW"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoringResult:
    """
    Output of :func:`calculate_confidence`.

    Attributes
    ----------
    confidence_score : float
        Rank-weighted mean similarity in [0.0, 1.0].
    band : ConfidenceBand
        Human-readable label for the score range.
    top_score : float
        Raw similarity score of the single best-matching chunk.
    num_chunks : int
        Number of retrieved chunks used in the calculation.
    """
    confidence_score: float
    band: ConfidenceBand
    top_score: float
    num_chunks: int

    def __str__(self) -> str:
        return (
            f"confidence={self.confidence_score:.3f} "
            f"({self.band}), top_chunk_score={self.top_score:.3f}, "
            f"chunks_used={self.num_chunks}"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_confidence(chunks: List[RetrievedChunk]) -> ScoringResult:
    """
    Compute a single confidence score from a list of retrieved chunks.

    Parameters
    ----------
    chunks : list[RetrievedChunk]
        Ordered list of retrieved chunks (most relevant first), as returned
        by ``rag.retriever.retrieve_context``.  May be empty.

    Returns
    -------
    ScoringResult
        Frozen dataclass containing ``confidence_score``, ``band``,
        ``top_score``, and ``num_chunks``.  If ``chunks`` is empty,
        returns a zero-confidence result.

    Examples
    --------
    >>> from core.vectorstore import RetrievedChunk
    >>> chunks = [
    ...     RetrievedChunk(id="a", document="...", distance=0.10, score=0.95),
    ...     RetrievedChunk(id="b", document="...", distance=0.40, score=0.80),
    ... ]
    >>> result = calculate_confidence(chunks)
    >>> result.confidence_score  # weighted: (0.95*1 + 0.80*0.5) / 1.5 = 0.90
    0.9
    >>> result.band
    <ConfidenceBand.HIGH: 'HIGH'>
    """
    if not chunks:
        logger.debug("calculate_confidence: no chunks — returning zero confidence.")
        return ScoringResult(
            confidence_score=0.0,
            band=ConfidenceBand.VERY_LOW,
            top_score=0.0,
            num_chunks=0,
        )

    # Rank-weighted mean
    total_weight = 0.0
    weighted_sum = 0.0
    for rank, chunk in enumerate(chunks):
        weight = 1.0 / (rank + 1)
        weighted_sum  += chunk.score * weight
        total_weight  += weight

    confidence = weighted_sum / total_weight if total_weight > 0 else 0.0

    # Clamp then round once — band classification and the stored score
    # must use the identical value to avoid threshold boundary mismatches.
    confidence = round(max(0.0, min(1.0, confidence)), 4)

    top_score = round(chunks[0].score, 4)

    band = _score_to_band(confidence)   # operates on the already-rounded value

    result = ScoringResult(
        confidence_score=confidence,
        band=band,
        top_score=top_score,
        num_chunks=len(chunks),
    )
    logger.debug("calculate_confidence: %s", result)
    return result


def _score_to_band(score: float) -> ConfidenceBand:
    """Map a raw [0, 1] score to a ``ConfidenceBand``."""
    if score >= HIGH_THRESHOLD:
        return ConfidenceBand.HIGH
    if score >= MEDIUM_THRESHOLD:
        return ConfidenceBand.MEDIUM
    if score >= LOW_THRESHOLD:
        return ConfidenceBand.LOW
    return ConfidenceBand.VERY_LOW


def score_to_band(score: float) -> ConfidenceBand:
    """
    Public wrapper around :func:`_score_to_band` for use outside this module.

    Parameters
    ----------
    score : float
        A similarity or confidence score in [0.0, 1.0].

    Returns
    -------
    ConfidenceBand
    """
    return _score_to_band(max(0.0, min(1.0, score)))


def format_confidence_display(result: ScoringResult) -> str:
    """
    Format a ``ScoringResult`` as a human-readable string for the Gradio UI.

    Parameters
    ----------
    result : ScoringResult

    Returns
    -------
    str
        E.g. ``"🟢 HIGH (0.87) — based on 5 source chunk(s)"``
    """
    BAND_EMOJI = {
        ConfidenceBand.HIGH:     "🟢",
        ConfidenceBand.MEDIUM:   "🟡",
        ConfidenceBand.LOW:      "🟠",
        ConfidenceBand.VERY_LOW: "🔴",
    }
    emoji = BAND_EMOJI.get(result.band, "⚪")
    return (
        f"{emoji} {result.band.value} "
        f"({result.confidence_score:.0%}) "
        f"— based on {result.num_chunks} source chunk(s)"
    )