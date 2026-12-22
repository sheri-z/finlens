"""Logging: one JSON object per line, with a level, an event name and the request it belongs to.

Levels and what they mean in this project:
    DEBUG     detail for finding a bug: scores of every candidate page, every rerank batch
    INFO      a step succeeded: route, retrieve, answer, comparison, web search, reload, each
              request (`ask.ok`). This is the normal flow, and it is logged on purpose
    WARNING   something went wrong but the request still got an answer: fallback to the web,
              a cited page that was never retrieved, a unit corrected, a rejected request
    ERROR     one request failed (an exception, a timeout)
    CRITICAL  the service cannot work: no API key, no knowledge base, OpenAI refuses the key
              or has no credit left. Every request will fail until someone acts

Every line has `time`, `level` (also as `severity`, for Cloud Logging), `logger`, `event` and,
inside a request, `request_id`.
Other fields depend on the event. The question text is never logged unless LOG_QUESTIONS is on.
Never put a secret in a field.

Set LOG_LEVEL (default INFO) to change the threshold, and LOG_FILE to also write a rotating file
(5 MB per file, 3 files kept). The lines always go to standard output, where Cloud Run
collects them.
"""

import contextvars
import json
import logging
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler

from finlens.config import get_settings
from finlens.paths import PROJECT_ROOT

ROOT_LOGGER = "finlens"
_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)


def set_request_id(request_id: str | None) -> None:
    """Attach a request id to every line logged in this request (threads included)."""
    _request_id.set(request_id)


def current_request_id() -> str | None:
    return _request_id.get()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "severity": record.levelname,  # the field Google Cloud Logging reads the level from
            "logger": record.name.removeprefix(ROOT_LOGGER + "."),
            "event": record.getMessage(),
        }
        request_id = current_request_id()
        if request_id:
            line["request_id"] = request_id
        line.update(getattr(record, "fields", {}))
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


def configure_logging() -> None:
    """Set up the `finlens` logger. Safe to call twice."""
    logger = logging.getLogger(ROOT_LOGGER)
    if getattr(logger, "_configured", False):
        return
    settings = get_settings()
    logger.setLevel(settings.log_level.upper())
    logger.propagate = False
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings.log_file:
        path = PROJECT_ROOT / settings.log_file
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        )
    for handler in handlers:
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger._configured = True  # type: ignore[attr-defined]


def log_event(logger: logging.Logger, level: int, event: str, **fields) -> None:
    """Log `event` with extra fields: log_event(logger, logging.INFO, "route.ok", company="AA")."""
    logger.log(level, event, extra={"fields": fields})
