"""
api/main.py
===========
Primary application entry point.

Responsibilities
----------------
1. Load environment variables from ``.env`` (via python-dotenv).
2. Configure structured logging.
3. Create the FastAPI application instance.
4. Register the ``/api`` router (routes.py).
5. Mount the Gradio UI at ``/`` so the full app is served from a single port.
6. Pre-warm the embedding model on startup to eliminate cold-start latency
   for the first real user request.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Load .env BEFORE any other import that might read env vars
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv, find_dotenv
    _dotenv_path = find_dotenv(usecwd=True)
    if _dotenv_path:
        load_dotenv(_dotenv_path, override=False)
except ImportError:
    pass  # python-dotenv is optional; env vars may come from the platform

# ---------------------------------------------------------------------------
# 2. Logging configuration
# ---------------------------------------------------------------------------

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 3. Ensure required data directories exist
# ---------------------------------------------------------------------------

for _dir in ("data/uploads", "data/index"):
    Path(_dir).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 4. FastAPI app + lifespan
# ---------------------------------------------------------------------------

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("═" * 60)
    logger.info("Logistics RAG System — starting up")
    logger.info("═" * 60)

    # Embedding warmup
    try:
        from core.embeddings import warmup as embed_warmup
        embed_warmup()
        logger.info("Embedding model warmed up ✓")
    except Exception as exc:
        logger.warning("Embedding warmup failed (non-fatal): %s", exc)

    # Reverted back to Zephyr due to HF inference constraints on Mistral
    hf_model = os.environ.get("HF_MODEL", "HuggingFaceH4/zephyr-7b-beta")
    hf_token_set = bool(os.environ.get("HF_TOKEN", "").strip())
    logger.info("LLM model: %s", hf_model)
    logger.info("HF_TOKEN present: %s", hf_token_set)
    if not hf_token_set:
        logger.warning(
            "HF_TOKEN is not set — /ask and /extract endpoints will fail. "
            "Add HF_TOKEN to your .env file or Space secrets."
        )

    # FIXED: Removed the hardcoded 7860 port from the log
    logger.info("API ready — listening for requests")
    logger.info("─" * 60)

    yield  # application runs

    logger.info("Logistics RAG System — shutting down")

# ---------------------------------------------------------------------------
# Build the base FastAPI app FIRST
# ---------------------------------------------------------------------------

_fastapi_app = FastAPI(
    title="Logistics Document Intelligence API",
    description=(
        "RAG pipeline for logistics documents: upload, query, and extract "
        "structured shipment data using local embeddings + Zephyr via HF."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

_fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# 5. Register API router under /api prefix
# ---------------------------------------------------------------------------

_fastapi_app.include_router(router, prefix="/api", tags=["RAG Pipeline"])

# ---------------------------------------------------------------------------
# 6. Mount Gradio UI at root "/"
# ---------------------------------------------------------------------------

import gradio as gr
from ui.app import build_ui

# FIXED: Removed the hardcoded _API_BASE override entirely so it respects ui/app.py
_gradio_blocks = build_ui()

app = gr.mount_gradio_app(_fastapi_app, _gradio_blocks, path="/")

logger.info("Gradio UI mounted at '/'  |  FastAPI routes at '/api/*'")

# ---------------------------------------------------------------------------
# Local development shortcut
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=LOG_LEVEL.lower(),
    )