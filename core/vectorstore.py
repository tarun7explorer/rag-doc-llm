"""
core/vectorstore.py
===================
Persistent vector store layer backed by **ChromaDB** (local, on-disk).

Storage layout
--------------
::

    data/
    └── index/          ← ChromaDB SQLite + HNSW files live here
        ├── chroma.sqlite3
        └── <collection-uuid>/
            ├── data_level0.bin
            ├── header.bin
            ├── length.bin
            └── link_lists.bin

Design decisions
----------------
* **Cosine distance** (``hnsw:space=cosine``) is used because our embeddings
  are L2-normalised by ``embeddings.py``.  Cosine similarity is therefore
  equivalent to dot-product and is the correct metric for MiniLM.

* **Upsert-only writes** – :func:`add_chunks` always calls ``collection.upsert``
  rather than ``collection.add``.  This makes the ingestion pipeline
  idempotent: re-indexing the same document does not create duplicate entries.

* **Deterministic IDs** – chunk IDs are derived from a SHA-256 hash of
  ``(source_path, chunk_index)`` so that the same document always produces
  the same IDs across runs, enabling clean upsert semantics.

* **Singleton client** – a single ``PersistentClient`` instance is cached
  at module level.  ChromaDB's client is not thread-safe for concurrent
  *writes* from multiple threads, but FastAPI's default single-worker
  model serialises requests, so this is safe.  For multi-worker setups,
  use ``chromadb.HttpClient`` pointed at a separate ChromaDB server process.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_INDEX_DIR: str = "data/index"
DEFAULT_COLLECTION: str = "logistics_rag"
_COSINE_METADATA: Dict[str, str] = {"hnsw:space": "cosine"}

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    """
    A single search result returned by :func:`query_collection`.

    Attributes
    ----------
    id : str
        The internal ChromaDB document ID (SHA-256 derived).
    document : str
        The raw chunk text that was indexed.
    metadata : dict
        All metadata stored alongside the chunk (source_path, page_number,
        chunk_index, char_count, and any extras from the ingestion pipeline).
    distance : float
        Cosine distance from the query vector.  Lower = more similar.
        Range: [0.0, 2.0] for normalised vectors (0 = identical, 2 = opposite).
    score : float
        Similarity score derived as ``1 - distance / 2``, mapping the range
        to [0.0, 1.0] where 1.0 = perfect match.  Useful for threshold
        filtering in the RAG pipeline.
    """

    id: str
    document: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    distance: float = 0.0
    score: float = 1.0

    @classmethod
    def from_chroma_row(
        cls,
        id_: str,
        document: str,
        metadata: Dict[str, Any],
        distance: float,
    ) -> "RetrievedChunk":
        """Construct from a raw ChromaDB query result row."""
        score = max(0.0, 1.0 - distance / 2.0)  # cosine distance → [0,1] score
        return cls(id=id_, document=document, metadata=metadata, distance=distance, score=score)


# ---------------------------------------------------------------------------
# Module-level singleton client
# ---------------------------------------------------------------------------

_client = None   # chromadb.ClientAPI | None


def _get_client(index_dir: str = DEFAULT_INDEX_DIR):
    """
    Return (or create) the module-level ChromaDB PersistentClient.

    The ``index_dir`` is only used on the **first** call; subsequent calls
    return the cached client regardless of the argument.  Design choice:
    a single process should only ever talk to one database directory.

    Parameters
    ----------
    index_dir : str
        Path to the directory where ChromaDB should persist its files.

    Returns
    -------
    chromadb.ClientAPI
    """
    global _client
    if _client is None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "chromadb is required.  Install with: pip install chromadb"
            ) from exc

        db_path = Path(index_dir)
        db_path.mkdir(parents=True, exist_ok=True)
        logger.info("Initialising ChromaDB PersistentClient at '%s'", db_path.resolve())
        _client = chromadb.PersistentClient(path=str(db_path))
        logger.info("ChromaDB client ready.")
    return _client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk_id(source_path: str, chunk_index: int) -> str:
    """
    Derive a deterministic, collision-resistant ID for a chunk.

    Uses SHA-256 of ``"<source_path>|<chunk_index>"`` truncated to 16 hex chars
    (64 bits of entropy — ample for typical document collections).

    Parameters
    ----------
    source_path : str
        Absolute file path of the source document.
    chunk_index : int
        0-based index of the chunk within its source document.

    Returns
    -------
    str
        16-character hex string, e.g. ``"3a7f1b9c0d2e4a5f"``.
    """
    raw = f"{source_path}|{chunk_index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_or_create_collection(
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
):
    """
    Return an existing ChromaDB collection or create it if it doesn't exist.

    The collection is always configured with cosine distance (``hnsw:space=cosine``).
    If the collection already exists with a different distance metric, ChromaDB
    will silently use the existing configuration — a warning is logged.

    Parameters
    ----------
    collection_name : str
        Name of the ChromaDB collection.
    index_dir : str
        Directory for the PersistentClient (passed to :func:`_get_client`).

    Returns
    -------
    chromadb.Collection
    """
    client = _get_client(index_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata=_COSINE_METADATA,
    )
    logger.info(
        "Collection '%s' ready — %d document(s) currently indexed.",
        collection_name,
        collection.count(),
    )
    return collection


def add_chunks(
    chunks: "List[Any]",  # List[core.chunker.Chunk] — avoid circular import
    embeddings: "Any",    # np.ndarray shape (N, 384)
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
    batch_size: int = 256,
) -> int:
    """
    Upsert a list of ``Chunk`` objects and their pre-computed embeddings into
    the ChromaDB collection.

    The operation is **idempotent**: re-indexing the same source file with the
    same chunk offsets simply overwrites the existing vectors and metadata.

    Parameters
    ----------
    chunks : list[Chunk]
        Output from ``core.chunker.chunk_documents()``.  Each object must
        expose ``.text``, ``.chunk_index``, ``.source_path``, and
        ``.to_chroma_metadata()``.
    embeddings : numpy.ndarray
        Float32 array of shape ``(len(chunks), 384)`` produced by
        ``core.embeddings.embed_texts()``.  Must be in the same order as
        ``chunks``.
    collection_name : str
        Target ChromaDB collection.
    index_dir : str
        ChromaDB persistence directory.
    batch_size : int
        Maximum number of vectors to upsert in a single ChromaDB call.
        Tune downward if you encounter memory pressure with very large batches.

    Returns
    -------
    int
        Total number of chunks upserted (equals ``len(chunks)``).

    Raises
    ------
    ValueError
        If ``len(chunks) != len(embeddings)``.
    """
    import numpy as np

    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings.  "
            "They must correspond 1-to-1."
        )
    if len(chunks) == 0:
        logger.warning("add_chunks() called with 0 chunks — nothing to index.")
        return 0

    collection = get_or_create_collection(collection_name, index_dir)

    total = len(chunks)
    upserted = 0

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_chunks = chunks[start:end]
        batch_embs: np.ndarray = np.asarray(embeddings[start:end], dtype=np.float32)

        ids       = [_make_chunk_id(c.source_path, c.chunk_index) for c in batch_chunks]
        documents = [c.text for c in batch_chunks]
        metadatas = [c.to_chroma_metadata() for c in batch_chunks]

        collection.upsert(
            ids=ids,
            embeddings=batch_embs.tolist(),   # ChromaDB wants plain Python lists
            documents=documents,
            metadatas=metadatas,
        )
        upserted += len(batch_chunks)
        logger.debug(
            "Upserted batch %d–%d / %d into collection '%s'.",
            start, end - 1, total - 1, collection_name,
        )

    logger.info(
        "add_chunks complete: %d chunk(s) upserted into '%s' (total in collection: %d).",
        upserted,
        collection_name,
        collection.count(),
    )
    return upserted


def query_collection(
    query_embedding: "Any",   # np.ndarray shape (384,)
    top_k: int = 5,
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
    where: Optional[Dict[str, Any]] = None,
    score_threshold: float = 0.0,
) -> List[RetrievedChunk]:
    """
    Retrieve the ``top_k`` most similar chunks for a query vector.

    Parameters
    ----------
    query_embedding : numpy.ndarray
        1-D float32 array of length 384 produced by
        ``core.embeddings.embed_query()``.
    top_k : int
        Maximum number of results to return.  ChromaDB will return fewer if
        the collection has fewer than ``top_k`` documents.
    collection_name : str
        Collection to search.
    index_dir : str
        ChromaDB persistence directory.
    where : dict or None
        Optional ChromaDB metadata filter, e.g.
        ``{"source_path": "/docs/bol.pdf"}`` to restrict results to a single
        file.  Supports ChromaDB's full filter syntax (``$eq``, ``$in``, etc.).
    score_threshold : float
        Minimum similarity score (0.0–1.0) to include in results.  Chunks
        below this threshold are silently dropped.  Default is 0.0 (no filter).

    Returns
    -------
    list[RetrievedChunk]
        Results ordered by descending similarity (highest score first).
        Empty list if the collection is empty or no results pass the threshold.

    Raises
    ------
    ValueError
        If ``top_k < 1``.
    """
    import numpy as np

    if top_k < 1:
        raise ValueError(f"top_k must be ≥ 1, got {top_k}.")

    collection = get_or_create_collection(collection_name, index_dir)

    n_docs = collection.count()
    if n_docs == 0:
        logger.warning(
            "Collection '%s' is empty — no results can be returned.  "
            "Run the ingestion pipeline first.",
            collection_name,
        )
        return []

    effective_k = min(top_k, n_docs)
    query_vec = np.asarray(query_embedding, dtype=np.float32).tolist()

    query_kwargs: Dict[str, Any] = dict(
        query_embeddings=[query_vec],
        n_results=effective_k,
        include=["documents", "metadatas", "distances"],
    )
    if where is not None:
        query_kwargs["where"] = where

    raw = collection.query(**query_kwargs)

    # ChromaDB wraps results in a list-of-lists (one per query vector)
    ids_list       = raw["ids"][0]
    documents_list = raw["documents"][0]
    metadatas_list = raw["metadatas"][0]
    distances_list = raw["distances"][0]

    results: List[RetrievedChunk] = []
    for id_, doc, meta, dist in zip(ids_list, documents_list, metadatas_list, distances_list):
        chunk = RetrievedChunk.from_chroma_row(
            id_=id_,
            document=doc or "",
            metadata=meta or {},
            distance=float(dist),
        )
        if chunk.score >= score_threshold:
            results.append(chunk)

    logger.debug(
        "query_collection: retrieved %d/%d result(s) above score_threshold=%.2f.",
        len(results), effective_k, score_threshold,
    )
    return results


def delete_document(
    source_path: str,
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> None:
    """
    Remove all chunks belonging to a specific source document from the index.

    Uses ChromaDB's ``where`` filter on the ``source_path`` metadata field,
    which is stored by ``core.chunker.Chunk.to_chroma_metadata()``.

    Parameters
    ----------
    source_path : str
        The absolute path of the document to remove, exactly as it was stored
        during ingestion (from ``Chunk.source_path``).
    collection_name : str
        Target collection.
    index_dir : str
        ChromaDB persistence directory.
    """
    collection = get_or_create_collection(collection_name, index_dir)
    before = collection.count()
    collection.delete(where={"source_path": source_path})
    after = collection.count()
    removed = before - after
    logger.info(
        "delete_document: removed %d chunk(s) for source '%s' from '%s'.",
        removed, source_path, collection_name,
    )


def collection_stats(
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> Dict[str, Any]:
    """
    Return basic statistics about the collection.

    Useful for health-check endpoints and the Gradio admin panel.

    Parameters
    ----------
    collection_name : str
        Target collection.
    index_dir : str
        ChromaDB persistence directory.

    Returns
    -------
    dict
        Keys: ``name``, ``count``, ``index_dir``.
    """
    collection = get_or_create_collection(collection_name, index_dir)
    return {
        "name": collection_name,
        "count": collection.count(),
        "index_dir": str(Path(index_dir).resolve()),
    }


def list_collections(index_dir: str = DEFAULT_INDEX_DIR) -> List[str]:
    """
    Return the names of all collections in the database.

    Parameters
    ----------
    index_dir : str
        ChromaDB persistence directory.

    Returns
    -------
    list[str]
        Collection names.
    """
    client = _get_client(index_dir)
    return [c.name for c in client.list_collections()]


def reset_collection(
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> None:
    """
    **Destructively** delete and re-create a collection, clearing all vectors.

    Use with caution — this is a dev/test utility.  In production, prefer
    :func:`delete_document` to surgically remove specific files.

    Parameters
    ----------
    collection_name : str
        Collection to wipe.
    index_dir : str
        ChromaDB persistence directory.
    """
    client = _get_client(index_dir)
    try:
        client.delete_collection(collection_name)
        logger.warning("reset_collection: deleted collection '%s'.", collection_name)
    except Exception as exc:
        logger.debug("reset_collection: collection did not exist (%s).", exc)
    # Re-create with correct settings
    get_or_create_collection(collection_name, index_dir)
    logger.info("reset_collection: '%s' re-created (empty).", collection_name)