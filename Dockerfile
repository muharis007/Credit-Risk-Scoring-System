# ──────────────────────────────────────────────────────────────
# Credit Risk Scoring System — Docker Image
# ──────────────────────────────────────────────────────────────
# Multi-stage build: first train the model, then serve the API.
#
# Build:  docker build -t credit-risk-api .
# Run:    docker run -p 8000:8000 credit-risk-api
# ──────────────────────────────────────────────────────────────

FROM python:3.11-slim AS base

WORKDIR /app

# System dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ src/
COPY main.py .

# ── Stage: Train models ──
FROM base AS trainer
RUN python main.py

# ── Stage: Production API ──
FROM base AS production

# Copy trained artifacts from trainer stage
COPY --from=trainer /app/models/ models/
COPY --from=trainer /app/data/ data/
COPY --from=trainer /app/outputs/ outputs/

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Run API server
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
