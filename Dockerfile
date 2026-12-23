# Serving image: the API and the knowledge base, without Docling, torch or RAGAS.
# Build the knowledge base first, then package it:
#   scripts/package_kb.sh                 # with the Milvus Lite file, for a service on its own
#   VECTORS=no scripts/package_kb.sh      # deployed with Zilliz Cloud and a bucket (KB_BUCKET):
#                                         # the image holds a copy of the files, and the service
#                                         # downloads only what changed in the bucket at startup
#   docker build -t finlens .
#   docker run --rm -p 8000:8000 --env-file .env finlens
# .env must hold OPENAI_API_KEY and API_KEY. The image does not contain them. An image packaged
# with VECTORS=no also needs MILVUS_URI and MILVUS_TOKEN (Zilliz Cloud); with KB_BUCKET set, it
# needs Google credentials that can read the bucket and start the update job (on Cloud Run: the
# service account). The web page (/) and the Swagger UI (/docs) come with the code in src/.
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

# The service writes into its data directory: Milvus Lite (a lock file, its logs), and the files
# it copies from the bucket. So the service user must own it.
RUN useradd --create-home app && mkdir /app/logs && chown app /app/logs
COPY --chown=app:app deploy/kb /app/data/kb
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD /app/.venv/bin/python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'))"

# Hosting platforms such as Cloud Run and Render pass the port to listen on as PORT.
CMD ["sh", "-c", "API_PORT=${PORT:-8000} LOG_FILE=/app/logs/requests.jsonl exec /app/.venv/bin/python -m finlens.main"]
