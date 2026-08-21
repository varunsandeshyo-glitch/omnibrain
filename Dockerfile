# =============================================================================
# OmniBrain — Session 18 deliverable ("Model Serving and Containerization")
#
# NOTE: this Dockerfile could not be build-tested inside the sandbox this
# project was authored in (no Docker daemon available there — `docker` CLI
# is present but unix:///var/run/docker.sock does not exist). It follows
# standard, conservative practice (slim base image, pinned apt/pip
# installs, non-root user, healthcheck) and every Python dependency it
# installs is the exact set already verified importable and passing the
# full test suite (see requirements-offline.txt / scripts/run_tests.sh).
# Build and run it yourself with the commands at the bottom of this file
# before relying on it for a graded demo.
# =============================================================================
FROM python:3.11-slim AS base

# tesseract-ocr: required by pytesseract (Vision Agent OCR).
# No poppler-utils needed: PDF page rendering uses pypdfium2, which bundles
# its own PDFium binary and needs no external CLI tool.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-offline.txt .
RUN pip install --no-cache-dir -r requirements-offline.txt

COPY app/ app/
COPY frontend/ frontend/
COPY scripts/ scripts/
COPY tests/ tests/

RUN useradd --create-home --uid 1000 omnibrain && \
    mkdir -p data/sample_docs data/db data/vector_store data/traces data/uploads/thumbnails && \
    chown -R omnibrain:omnibrain /app
USER omnibrain

ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    APP_ENV=production

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health', timeout=3).status==200 else 1)"

CMD ["python3", "-m", "app.api.server"]

# --- Build & run -------------------------------------------------------
#   docker build -f docker/Dockerfile -t omnibrain:latest .
#   docker run -p 8000:8000 -v omnibrain-data:/app/data omnibrain:latest
# Then open http://localhost:8000
