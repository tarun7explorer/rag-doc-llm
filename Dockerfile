# ── Base image ───────────────────────────────────────────────────────────────
# Python 3.10-slim keeps the image small while matching HF Spaces' default env.
FROM python:3.10-slim

# ── System dependencies ───────────────────────────────────────────────────────
# libgomp1  : OpenMP runtime required by chromadb's HNSW index (hnswlib)
# poppler-utils, libmagic1: optional but useful for robust PDF handling
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        poppler-utils \
        libmagic1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy requirements first so Docker can cache this layer independently.
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────────────────────
COPY . .

# ── Runtime directories ───────────────────────────────────────────────────────
# Create the upload and index dirs so the app never has to create them at runtime
# (useful when the container filesystem is read-only except for mounted volumes).
RUN mkdir -p data/uploads data/index

# ── HuggingFace Spaces: non-root user ─────────────────────────────────────────
# HF Spaces runs containers as UID 1000 by default.
# Create the user and grant ownership of the working directory.
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# ── Expose the port HF Spaces expects ────────────────────────────────────────
EXPOSE 7860

# ── Health-check (optional — HF Spaces polls / by default) ───────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/api/stats || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]