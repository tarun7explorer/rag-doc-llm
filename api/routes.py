"""
api/routes.py
=============
FastAPI router exposing three endpoints:

  POST /upload  — ingest a logistics document into the vector store
  POST /ask     — answer a natural-language question via RAG
  POST /extract — extract structured shipment fields from a document

All heavy lifting is delegated to the core/* and rag/* modules so this
file stays thin: parse the HTTP request, call the right function, return
a clean JSON response.
"""

from __future__ import annotations

import logging
import shutil
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from core.chunker import chunk_documents
from core.embeddings import embed_texts
from core.parser import parse_document
from core.vectorstore import (
    DEFAULT_COLLECTION,
    DEFAULT_INDEX_DIR,
    add_chunks,
    collection_stats,
    delete_document,
)

from extraction.extractor import extract_shipment_data, ExtractionResult
from rag.generator import ask_question

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".text", ".log", ".csv"}


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    query: str
    top_k: int = 5
    score_threshold: float = 0.0
    relevance_threshold: Optional[float] = None
    source_filter: Optional[Dict[str, Any]] = None


class ExtractRequest(BaseModel):
    source_path: str   # absolute path of already-uploaded file
    required_fields: Optional[list[str]] = None


class DeleteRequest(BaseModel):
    source_path: str


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _validate_extension(filename: str) -> str:
    """Raise HTTP 400 if the file extension is not supported."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )
    return suffix


# ---------------------------------------------------------------------------
# POST /upload
# ---------------------------------------------------------------------------


@router.post("/upload", summary="Ingest a logistics document into the vector store")
async def upload_document(
    file: UploadFile = File(..., description="PDF, DOCX, or TXT file to ingest"),
    collection_name: str = Form(DEFAULT_COLLECTION),
    index_dir: str = Form(DEFAULT_INDEX_DIR),
) -> JSONResponse:
    """
    Save the uploaded file to ``data/uploads/``, parse it, chunk it, embed
    the chunks, and upsert them into ChromaDB.

    Returns
    -------
    JSON with keys: ``filename``, ``source_path``, ``pages``, ``chunks``,
    ``collection``, ``message``.
    """
    filename = file.filename or "unnamed_upload"
    _validate_extension(filename)

    # Sanitise filename to prevent directory traversal
    safe_name = Path(filename).name
    dest_path = UPLOAD_DIR / safe_name

    # Stream the upload to disk
    try:
        with dest_path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
    except Exception as exc:
        logger.exception("Failed to save uploaded file '%s': %s", safe_name, exc)
        raise HTTPException(status_code=500, detail=f"File save error: {exc}") from exc
    finally:
        await file.close()

    logger.info("Saved upload: %s (%d bytes)", dest_path, dest_path.stat().st_size)

    # --- Parse ---
    try:
        pages = parse_document(str(dest_path))
    except Exception as exc:
        logger.exception("Parsing failed for '%s': %s", dest_path, exc)
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Parse error: {exc}") from exc

    if not pages:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail="No extractable content found in the uploaded file.",
        )

    # --- Chunk ---
    try:
        chunks = chunk_documents(pages, extra_metadata={"original_filename": safe_name})
    except Exception as exc:
        logger.exception("Chunking failed for '%s': %s", dest_path, exc)
        raise HTTPException(status_code=500, detail=f"Chunking error: {exc}") from exc

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="Document produced zero chunks after parsing. File may be empty.",
        )

    # --- Embed ---
    try:
        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts, show_progress=False)
    except Exception as exc:
        logger.exception("Embedding failed for '%s': %s", dest_path, exc)
        raise HTTPException(status_code=500, detail=f"Embedding error: {exc}") from exc

    # --- Store ---
    try:
        upserted = add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            collection_name=collection_name,
            index_dir=index_dir,
        )
    except Exception as exc:
        logger.exception("Vector store write failed for '%s': %s", dest_path, exc)
        raise HTTPException(status_code=500, detail=f"Vector store error: {exc}") from exc

    logger.info(
        "Ingestion complete: '%s' → %d page(s), %d chunk(s) upserted.",
        safe_name, len(pages), upserted,
    )

    return JSONResponse(
        status_code=200,
        content={
            "message":     f"Successfully ingested '{safe_name}'.",
            "filename":    safe_name,
            "source_path": str(dest_path.resolve()),
            "pages":       len(pages),
            "chunks":      upserted,
            "collection":  collection_name,
        },
    )


# ---------------------------------------------------------------------------
# POST /ask
# ---------------------------------------------------------------------------


@router.post("/ask", summary="Answer a question via RAG over indexed documents")
async def ask(body: AskRequest) -> JSONResponse:
    """
    Execute the full RAG pipeline (retrieve → score → guardrail → generate)
    and return a structured answer.

    The response mirrors the contract from ``rag.generator.ask_question``:
    ``answer``, ``sources``, ``confidence_score``, ``confidence_band``,
    ``guardrail_passed``, ``query``.
    """
    if not body.query or not body.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        result = ask_question(
            query=body.query,
            top_k=body.top_k,
            score_threshold=body.score_threshold,
            relevance_threshold=body.relevance_threshold,
            source_filter=body.source_filter,
        )
    except Exception as exc:
        logger.exception("ask_question raised unexpectedly: %s", exc)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    return JSONResponse(status_code=200, content=result)


# ---------------------------------------------------------------------------
# POST /extract
# ---------------------------------------------------------------------------


@router.post("/extract", summary="Extract structured shipment data from a document")
async def extract(body: ExtractRequest) -> JSONResponse:
    """
    Parse the specified file, pass its text to the LLM-based extractor,
    and return the validated ``ShipmentData`` fields.

    The ``source_path`` must refer to a file that was previously uploaded
    (e.g. the ``source_path`` returned by ``POST /upload``).

    Returns
    -------
    JSON with keys: ``success``, ``completeness``, ``fields_extracted``,
    ``data``, ``error`` (if any).
    """
    source = Path(body.source_path)
    if not source.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File not found: '{body.source_path}'. Upload it first.",
        )

    # Parse
    try:
        pages = parse_document(str(source))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Parse error: {exc}") from exc

    full_text = "\n\n".join(p.text for p in pages if p.text.strip())

    if not full_text.strip():
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in the specified file.",
        )

    # Extract
    try:
        result = extract_shipment_data(full_text)
    except Exception as exc:
        logger.exception("Extraction raised unexpectedly: %s", exc)
        raise HTTPException(status_code=500, detail=f"Extraction error: {exc}") from exc

    return JSONResponse(
        status_code=200,
        content={
            "success":          result.success,
            "completeness":     round(result.completeness, 4),   # 0.0–1.0 ratio; UI formats with :.0%
            "fields_extracted": result.fields_extracted,
            "data":             result.data.model_dump(exclude_none=False),
            "error":            result.error,
        },
    )


# ---------------------------------------------------------------------------
# POST /delete  (utility — remove a document's chunks from the index)
# ---------------------------------------------------------------------------


@router.post("/delete", summary="Remove all indexed chunks for a specific document")
async def delete(body: DeleteRequest) -> JSONResponse:
    """
    Delete every chunk belonging to ``source_path`` from the vector store.
    Does *not* delete the file from disk.
    """
    try:
        delete_document(source_path=body.source_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Delete error: {exc}") from exc

    return JSONResponse(
        status_code=200,
        content={"message": f"Chunks for '{body.source_path}' removed from index."},
    )


# ---------------------------------------------------------------------------
# GET /stats  (health / admin)
# ---------------------------------------------------------------------------


@router.get("/stats", summary="Return vector store statistics")
async def stats(
    collection_name: str = DEFAULT_COLLECTION,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> JSONResponse:
    """Return the number of indexed chunks and collection metadata."""
    try:
        info = collection_stats(collection_name=collection_name, index_dir=index_dir)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return JSONResponse(status_code=200, content=info)