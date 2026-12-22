"""Settings loaded from environment variables or the .env file."""

from functools import lru_cache

from openai import OpenAI
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finlens.paths import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    openai_api_key: SecretStr
    hybrid_search: bool = False  # merge BM25 keyword search into the vector search (RRF)
    llm_model: str = "gpt-4o-mini"  # tagging and reranking
    answer_model: str = "gpt-4o-mini"  # final answers; the original used o3-mini
    embedding_model: str = "text-embedding-3-small"

    # HTTP API (api.py). Every /ask call costs OpenAI credits, so access is limited.
    api_key: SecretStr | None = None  # required by the API; clients send it as X-API-Key
    rate_limit_per_minute: int = 10  # per client IP
    daily_request_limit: int = 200  # all clients together
    api_port: int = 8000
    # 127.0.0.1 keeps the API on this computer. A container must listen on 0.0.0.0.
    api_host: str = "127.0.0.1"
    # Vector database. Empty: Milvus Lite, the file milvus.db in the data directory.
    # A server (http://host:19530) or Zilliz Cloud lifts the one-process limit of the file.
    milvus_uri: str | None = None
    milvus_token: SecretStr | None = None
    # Deployed knowledge base (see core/bucket.py). Empty: the files are on this computer.
    kb_bucket: str | None = None  # gs://name, or file:///folder for tests
    update_job: str = "finlens-update"  # the Cloud Run Job that parses new reports
    gcp_project: str | None = None  # default: the project of the credentials
    gcp_region: str = "asia-east1"
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR or CRITICAL
    log_file: str | None = None  # also write the request log here (rotating, 3 x 5 MB)
    log_questions: bool = False  # put the question text in the log; off: only its length


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_openai() -> OpenAI:
    return OpenAI(api_key=get_settings().openai_api_key.get_secret_value())
