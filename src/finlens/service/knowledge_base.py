"""The knowledge base seen from the running service: reload it, add or remove a report.

Two ways to run, chosen by KB_BUCKET:

    on this computer (KB_BUCKET empty)
        the files are in the data directory. An update runs in a background thread of the service:
        parse, clean, tag and ingest the new reports, then reload. Parsing needs Docling.

    deployed (KB_BUCKET set, see core/bucket.py)
        the files are in a bucket and the vectors in Zilliz Cloud. The service keeps a copy of the
        files in its data directory, made at startup. An update is a Cloud Run Job (the image with
        Docling): the service puts the PDF in the bucket and starts the job, the job writes
        status.json when it is done, and the service copies the new files and reloads the next
        time somebody asks for the status.
"""

import importlib.util
import logging
import threading
import uuid
from datetime import UTC, datetime

from finlens.config import get_settings
from finlens.core import bucket
from finlens.core.log import log_event
from finlens.model.domain import UpdateJob
from finlens.paths import DATA_DIR, METADATA_PATH, PDF_DIR
from finlens.pipeline.ingest import ingest_all
from finlens.pipeline.update import (
    SUBSET_PATH,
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
_synced_update: str | None = None  # finished_at of the last cloud update this service has loaded


class UpdateRunning(Exception):
    """A second change was asked for while an update is still running."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --- both modes -----------------------------------------------------------------------------------


def reload() -> int:
    """Load the knowledge base from disk again. Returns the number of companies.

    The count is read at once, so a broken metadata.json fails here and not in the next question.
    """
    routing.clear_cache()
    retrieval.clear_caches()
    return len(routing.companies())


def parsing_available() -> bool:
    """Deployed, the job parses; on this computer, the service does, if Docling is installed."""
    return bucket.configured() or importlib.util.find_spec("docling") is not None


def get_status() -> UpdateJob:
    if bucket.configured():
        return _cloud_status()
    with _lock:
        return UpdateJob(**vars(_job))


def start_update() -> bool:
    """Start the update. False if one is already running."""
    if bucket.configured():
        if get_status().state == "running":
            return False
        _start_cloud_job()
        return True
    with _lock:
        if _job.state == "running":
            return False
        _job.__dict__.update(UpdateJob(state="running", started_at=_now()).__dict__)
    threading.Thread(target=_run_update, name="knowledge-base-update", daemon=True).start()
    return True


def add_report(
    data: bytes, name: str, currency: str, industry: str, replaces: str | None = None
) -> str:
    """Store an uploaded PDF, list it, and start the update. Returns its sha1.

    With `replaces` (a sha1 prefix) the older report of the same company is removed.
    """
    if get_status().state == "running":
        raise UpdateRunning
    if bucket.configured():
        sync_from_bucket()  # the latest list of reports, before it is changed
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
    if bucket.configured():
        bucket.bucket().upload(PDF_DIR / f"{sha1}.pdf", f"{bucket.UPLOADS}{sha1}.pdf")
        (PDF_DIR / f"{sha1}.pdf").unlink(missing_ok=True)  # the job reads it from the bucket
        if old and old != sha1:
            bucket.delete_report_files(old)
        _upload_lists()
    log_event(logger, logging.INFO, "report.added", sha1=sha1, name=name, replaces=old)
    if not start_update():
        raise UpdateRunning
    return sha1


def remove_report(prefix: str) -> str:
    """Delete a report (its files and its vectors) and reload. Returns its sha1."""
    if get_status().state == "running":
        raise UpdateRunning
    if bucket.configured():
        sync_from_bucket()
    sha1 = find_sha1(prefix)
    unregister(sha1)
    if bucket.configured():
        bucket.delete_report_files(sha1)
        _upload_lists()
    reload()
    log_event(logger, logging.INFO, "report.removed", sha1=sha1)
    return sha1


# --- on this computer -----------------------------------------------------------------------------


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


# --- deployed -------------------------------------------------------------------------------------


def sync_from_bucket() -> dict:
    """Copy the files of the bucket that changed into the data directory."""
    result = bucket.download_knowledge_base(DATA_DIR)
    log_event(logger, logging.INFO, "bucket.synced", **result)
    return result


def _upload_lists() -> None:
    """The list of reports and the routing list, after a report was added or removed."""
    for path, name in ((SUBSET_PATH, "subset.csv"), (METADATA_PATH, "metadata.json")):
        if path.exists():
            bucket.bucket().upload(path, bucket.KB_PREFIX + name)


def _cloud_status() -> UpdateJob:
    """status.json of the bucket. A finished update that this service has not loaded yet is
    loaded now, so the next question sees the new report."""
    global _synced_update
    status = bucket.read_status()
    if not status:
        return UpdateJob()
    job = UpdateJob(**{k: status.get(k) for k in vars(UpdateJob())})
    if job.state == "done" and job.finished_at and job.finished_at != _synced_update:
        with _lock:
            if job.finished_at != _synced_update:
                sync_from_bucket()
                count = reload()
                _synced_update = job.finished_at
                log_event(logger, logging.INFO, "reload.ok", companies=count, after="cloud update")
    return job


def _start_cloud_job() -> None:
    bucket.write_status({"state": "running", "stage": "queued", "started_at": _now()})
    try:
        execution = run_cloud_job()
    except Exception as exc:
        bucket.write_status(
            {"state": "failed", "started_at": _now(), "finished_at": _now(), "error": str(exc)}
        )
        log_event(logger, logging.ERROR, "update.start_failed", error=str(exc))
        raise
    log_event(logger, logging.INFO, "update.started", execution=execution)


def run_cloud_job() -> str:
    """Start an execution of the update job through the Cloud Run API. Returns its name.

    Uses the service account of the service, which needs permission to run the job.
    """
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    settings = get_settings()
    credentials, project = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    project = settings.gcp_project or project
    url = (
        f"https://run.googleapis.com/v2/projects/{project}/locations/{settings.gcp_region}"
        f"/jobs/{settings.update_job}:run"
    )
    response = AuthorizedSession(credentials).post(url, json={}, timeout=30)
    response.raise_for_status()
    return response.json().get("metadata", {}).get("name", "")
