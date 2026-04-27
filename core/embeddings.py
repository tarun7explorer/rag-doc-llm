"""
core/embeddings.py
==================
Local embedding engine backed by ``sentence-transformers``.

Model: ``all-MiniLM-L6-v2``
  - 384-dimensional output
  - ~22 M parameters, < 100 MB on disk
  - Max input: 256 word-pieces  (≈ 180–220 words of logistics text)
  - Throughput: ~14 000 sentences/sec on CPU (batch_size=64)

Design
------
* **Singleton pattern via module-level cache** – the model is loaded once
  and reused across every call in the same process.  Loading SentenceTransformer
  is expensive (≈2–4 s cold-start); caching it eliminates that cost for every
  subsequent request.

* **Cosine-normalised embeddings** – ``normalize_embeddings=True`` ensures
  that every vector has L2-norm = 1.0.  This makes cosine similarity
  equivalent to a dot-product, which ChromaDB's ``hnsw:space=cosine`` index
  expects.

* **Batched encode** – all public functions accept a list of strings and
  forward them to the model in one batched call, taking advantage of
  sentence-transformers' built-in DataLoader-based batching.

* **Device auto-selection** – CUDA is used when available; otherwise CPU.
  The embedding model is small enough that CPU inference is still fast
  (< 50 ms for a typical 20-chunk document).
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384
DEFAULT_BATCH_SIZE: int = 64

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_model = None  # type: ignore[assignment]  # SentenceTransformer | None


def _get_model():
    """
    Return the loaded ``SentenceTransformer`` model, loading it on first call.

    Thread-safety note: Python's GIL makes this safe for the common case of
    a single-threaded FastAPI worker process.  For multi-worker deployments,
    each worker process loads its own copy (no shared memory concerns).

    Returns
    -------
    SentenceTransformer
        The cached model instance.

    Raises
    ------
    ImportError
        If ``sentence-transformers`` is not installed.
    RuntimeError
        If the model fails to load (e.g. no network and not cached).
    """
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required.  "
                "Install with: pip install sentence-transformers"
            ) from exc

        logger.info("Loading embedding model '%s' …", MODEL_NAME)
        try:
            _model = SentenceTransformer(MODEL_NAME)
            logger.info(
                "Embedding model loaded (dim=%d, device=%s).",
                EMBEDDING_DIM,
                _model.device,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer model '{MODEL_NAME}': {exc}\n"
                "Ensure the model is cached locally or that HuggingFace Hub is reachable."
            ) from exc

    return _model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_texts(
    texts: List[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Generate L2-normalised embeddings for a list of texts.

    Parameters
    ----------
    texts : list[str]
        Strings to embed.  Empty strings are allowed but produce meaningless
        vectors — callers should pre-filter them.
    batch_size : int
        Number of texts to encode per forward pass.  Larger values use more
        RAM but reduce per-item overhead.  Default is 64.
    show_progress : bool
        If ``True``, display a tqdm progress bar during encoding.  Useful for
        large offline ingestion jobs; leave ``False`` for API request paths.

    Returns
    -------
    numpy.ndarray
        Float32 array of shape ``(len(texts), 384)``.
        Each row is a unit-norm vector (cosine-ready).

    Raises
    ------
    ValueError
        If ``texts`` is empty.
    RuntimeError
        If model loading fails (propagated from :func:`_get_model`).

    Examples
    --------
    >>> vecs = embed_texts(["Container loaded at Shanghai port"])
    >>> vecs.shape
    (1, 384)
    >>> import numpy as np
    >>> np.isclose(np.linalg.norm(vecs[0]), 1.0)
    True
    """
    if not texts:
        raise ValueError("embed_texts() received an empty list — nothing to embed.")

    model = _get_model()

    logger.debug("Embedding %d text(s) with batch_size=%d …", len(texts), batch_size)

    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2-norm = 1 → cosine sim = dot product
    )

    # Guarantee float32 for ChromaDB compatibility
    embeddings = embeddings.astype(np.float32)

    logger.debug("Embeddings generated: shape=%s, dtype=%s", embeddings.shape, embeddings.dtype)
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Convenience wrapper to embed a single query string.

    Identical to ``embed_texts([query])[0]`` but avoids the list wrapping
    noise at the call site.

    Parameters
    ----------
    query : str
        The user's search / question string.

    Returns
    -------
    numpy.ndarray
        1-D float32 array of length 384.

    Examples
    --------
    >>> vec = embed_query("What is the gross weight on BOL-2024-78923?")
    >>> vec.shape
    (384,)
    """
    if not query or not query.strip():
        raise ValueError("embed_query() received an empty or whitespace-only string.")

    return embed_texts([query])[0]


def get_embedding_dim() -> int:
    """
    Return the output dimension of the current embedding model.

    Safe to call without triggering a model load — returns the compile-time
    constant ``EMBEDDING_DIM`` (384 for ``all-MiniLM-L6-v2``).

    Returns
    -------
    int
        Embedding vector length.
    """
    return EMBEDDING_DIM


def warmup() -> None:
    """
    Pre-load the model and run a single dummy encode to prime JIT caches.

    Call this once at application startup (e.g. inside the FastAPI
    ``lifespan`` handler) so that the first real user request does not
    pay the cold-start penalty.

    Raises
    ------
    RuntimeError
        If the model cannot be loaded.
    """
    logger.info("Warming up embedding model …")
    _get_model().encode(["warmup"], convert_to_numpy=True)
    logger.info("Embedding model warm-up complete.")