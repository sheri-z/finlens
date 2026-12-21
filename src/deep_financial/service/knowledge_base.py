"""The knowledge base on disk, seen from the running service.

Two things the API can ask for:
    reload()        forget what is cached in memory, so the next question reads the files again
    start_update()  parse, clean, tag and index the reports that are new or changed on disk, in the
                    background, then reload. The parsing needs Docling, which only a full
                    installation has (the container image leaves it out).

A report is added to the disk with `deep_financial.pipeline.update add ... --no-refresh`.
"""

import importlib.util
import logging
import threading
from datetime import UTC, datetime

from deep_financial.core.log import log_event
from deep_financial.model.domain import UpdateJob
from deep_financial.pipeline.ingest import ingest_all
from deep_financial.pipeline.update import UpdateFailed, refresh
from deep_financial.service import retrieval, routing

logger = logging.getLogger("deep_financial.knowledge_base")
_job = UpdateJob()
_lock = threading.Lock()


def reload() -> int:
    """Load the knowledge base from disk again. Returns the number of companies.

    The count is read at once, so a broken metadata.json fails here and not in the next question.
    """
    routing.clear_cache()
    retrieval.clear_caches()
    return len(routing.companies())


def parsing_available() -> bool:
    return importlib.util.find_spec("docling") is not None


def get_status() -> UpdateJob:
    with _lock:
        return UpdateJob(**vars(_job))


def start_update() -> bool:
    """Start the update in a background thread. False if one is already running."""
    with _lock:
        if _job.state == "running":
            return False
        _job.__dict__.update(
            UpdateJob(state="running", started_at=_now()).__dict__,
        )
    threading.Thread(target=_run_update, name="knowledge-base-update", daemon=True).start()
    return True


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _run_update() -> None:
    log_event(logger, logging.INFO, "update.started")

    def on_stage(stage: str, result: dict) -> None:
        with _lock:
            _job.stage = stage
        log_event(logger, logging.INFO, "update.stage_ok", stage=stage, seconds=result["seconds"])

    try:
        refresh(on_stage=on_stage, ingest=ingest_all)
        companies = reload()
    except UpdateFailed as exc:
        _finish("failed", error=str(exc))
        log_event(logger, logging.ERROR, "update.failed", error=str(exc))
        return
    except Exception as exc:  # the thread must always leave a final state behind
        _finish("failed", error=f"{type(exc).__name__}: {exc}")
        logger.error("update.failed", exc_info=True)
        return
    _finish("done", companies=companies)
    log_event(logger, logging.INFO, "update.ok", companies=companies)


def _finish(state: str, error: str | None = None, companies: int | None = None) -> None:
    with _lock:
        _job.state = state
        _job.error = error
        _job.companies = companies
        _job.finished_at = _now()
