"""The request log: one JSON line per request, to stdout and to a rotating file.

Set LOG_FILE to also write a file (5 MB per file, 3 files kept).
Never pass secrets to `log_request`. The question text is only logged if LOG_QUESTIONS is on.
"""

import json
import logging
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler

from deep_financial.config import get_settings
from deep_financial.paths import PROJECT_ROOT

request_log = logging.getLogger("deep_financial.requests")


def setup_request_log() -> None:
    """Safe to call twice."""
    if request_log.handlers:
        return
    request_log.setLevel(logging.INFO)
    request_log.propagate = False
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if get_settings().log_file:
        path = PROJECT_ROOT / get_settings().log_file
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        )
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        request_log.addHandler(handler)


def log_request(**fields) -> None:
    event = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
    request_log.info(json.dumps(event, ensure_ascii=False))
