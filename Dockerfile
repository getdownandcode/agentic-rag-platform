FROM node:24-slim AS web
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.11.23 AS uv
FROM python:3.12-slim
ARG INSTALL_INGEST=false
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" UV_COMPILE_BYTECODE=1 RAG_STORAGE_DIR=/app/data/storage
COPY pyproject.toml uv.lock README.md ./
RUN set -- --frozen --no-dev --no-install-project --extra postgres --extra retrieval --extra graph; \
    if [ "$INSTALL_INGEST" = "true" ]; then set -- "$@" --extra ingest; fi; \
    uv sync "$@"
COPY src/ src/
COPY data/ data/
COPY app.py ./
COPY --from=web /build/dist ./frontend/dist
RUN set -- --frozen --no-dev --extra postgres --extra retrieval --extra graph; \
    if [ "$INSTALL_INGEST" = "true" ]; then set -- "$@" --extra ingest; fi; \
    uv sync "$@" \
    && useradd --system --create-home --uid 10001 rag \
    && mkdir -p /app/data/storage \
    && chown -R rag:rag /app/data/storage
VOLUME ["/app/data/storage"]
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
