"""The knowledge base on disk, seen from the running service.

Two things the API can ask for:
    reload()        forget what is cached in memory, so the next question reads the files again
    start_update()  parse, clean, tag and index the reports that are new or changed on disk, in the
                    background, then reload. The parsing needs Docling, which only a full
                    installation has (the container image leaves it out).

A report is added to the disk with `finlens.pipeline.update add ... --no-refresh`.
"""

import importlib.util
import logging
import threading
import uuid
from datetime import UTC, datetime

from finlens.core.log import log_event
from finlens.model.domain import UpdateJob
from finlens.paths import DATA_DIR
from finlens.pipeline.ingest import ingest_all
from finlens.pipeline.update import (
    UpdateFailed,
    find_sha1,
    refresh,
    register,
    unregister,
)
from finlens.service import retrieval, routing

logger = logging.getLogger("finlens.knowledge_base")
_job = UpdateJob()
_lock = threading.Lock()


class UpdateRunning(Exception):
    """A second change was asked for while an update is still running."""


def add_report(
    data: bytes, name: str, currency: str, industry: str, replaces: str | None = None
) -> str:
    """Store an uploaded PDF, list it, and start the background update. Returns its sha1.

    With `replaces` (a sha1 prefix) the older report of the same company is removed.
    """
    if get_status().state == "running":
        raise UpdateRunning
    old = find_sha1(replaces) if replaces else None  # fails early on a wrong prefix
    uploads = DATA_DIR / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    upload = uploads / f"{uuid.uuid4().hex}.pdf"
    upload.write_bytes(data)
    try:
        sha1 = register(upload, name, currency, industry)
    finally:
        upload.unlink(missing_ok=True)
    if old and old != sha1:
        unregister(old)
    log_event(logger, logging.INFO, "report.added", sha1=sha1, name=name, replaces=old)
    if not start_update():
        raise UpdateRunning
    return sha1


def remove_report(prefix: str) -> str:
    """Delete a report (its files and its vectors) and reload. Returns its sha1."""
    if get_status().state == "running":
        raise UpdateRunning
    sha1 = find_sha1(prefix)
    unregister(sha1)
    reload()
    log_event(logger, logging.INFO, "report.removed", sha1=sha1)
    return sha1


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
