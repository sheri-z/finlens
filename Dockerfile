# Serving image: the API and the knowledge base, without Docling, torch or RAGAS.
# Build the knowledge base first, then package it:
#   scripts/package_kb.sh
#   docker build -t deep-financial .
#   docker run --rm -p 8000:8000 --env-file .env deep-financial
# .env must hold OPENAI_API_KEY and API_KEY. The image does not contain them.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.5 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken \
    RAG_DATA_DIR=/app/data/kb \
    API_HOST=0.0.0.0

WORKDIR /app

# Dependencies first, so editing the code does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-default-groups --no-editable

# tiktoken downloads its vocabulary on first use. Fetch it now, not when the first request arrives.
RUN /app/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

# Milvus Lite writes next to its data (a lock file, its own logs), so the service user must own it.
RUN useradd --create-home app && mkdir /app/logs && chown app /app/logs
COPY --chown=app:app deploy/kb /app/data/kb
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD /app/.venv/bin/python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'))"

# Hosting platforms such as Cloud Run and Render pass the port to listen on as PORT.
CMD ["sh", "-c", "API_PORT=${PORT:-8000} LOG_FILE=/app/logs/requests.jsonl exec /app/.venv/bin/python -m deep_financial.main"]
