"""The update job of the deployed service: process the reports waiting in the bucket.

Runs as a Cloud Run Job, started by the service after `POST /reports`. It needs the full
installation (Docling), which the service image leaves out, and a shared vector database
(MILVUS_URI, Zilliz Cloud).

    1. copy kb/ of the bucket into an empty data directory, with the upload times
    2. copy the PDFs from uploads/ into it
    3. run parse, clean, tag and ingest; reports that did not change are skipped by their stages,
       and ingest writes the vectors of the new reports to the vector database
    4. upload the new files and the routing list to kb/, move the PDFs to reports/
    5. write status.json, which the service reads to know when to reload

Usage (in the job container, with KB_BUCKET and MILVUS_URI set):
    python -m finlens.pipeline.cloud_job
"""

import json
import logging
import sys
from datetime import UTC, datetime

from finlens.core import bucket
from finlens.core.log import configure_logging, log_event
from finlens.paths import DATA_DIR, METADATA_PATH, PDF_DIR
from finlens.pipeline.update import UpdateFailed, refresh

logger = logging.getLogger("finlens.cloud_job")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _status(state: str, started_at: str, **fields) -> None:
    bucket.write_status({"state": state, "started_at": started_at, **fields})


def pending_reports() -> list[str]:
    """sha1 of the PDFs in uploads/."""
    return [
        b.name.removeprefix(bucket.UPLOADS).removesuffix(".pdf")
        for b in bucket.bucket().list(bucket.UPLOADS)
        if b.name.endswith(".pdf")
    ]


def run_job() -> dict:
    started_at = _now()
    _status("running", started_at, stage="download")
    synced = bucket.download_knowledge_base(DATA_DIR, keep_times=True)
    pending = pending_reports()
    for sha1 in pending:
        bucket.bucket().download(f"{bucket.UPLOADS}{sha1}.pdf", PDF_DIR / f"{sha1}.pdf")
    log_event(logger, logging.INFO, "job.started", pending=pending, **synced)

    def on_stage(stage: str, result: dict) -> None:
        _status("running", started_at, stage=stage)
        log_event(logger, logging.INFO, "job.stage_ok", stage=stage, seconds=result["seconds"])

    refresh(on_stage=on_stage)
    uploaded = bucket.upload_knowledge_base(DATA_DIR, sha1s=pending)
    for sha1 in pending:
        bucket.bucket().upload(PDF_DIR / f"{sha1}.pdf", f"{bucket.REPORTS}{sha1}.pdf")
        bucket.bucket().delete(f"{bucket.UPLOADS}{sha1}.pdf")
    companies = len(json.loads(METADATA_PATH.read_text())) if METADATA_PATH.exists() else 0
    result = {"reports": pending, "uploaded": uploaded, "companies": companies}
    _status("done", started_at, stage="ingest", finished_at=_now(), companies=companies)
    log_event(logger, logging.INFO, "job.ok", **result)
    return result


def main() -> None:
    configure_logging()
    started_at = _now()
    try:
        run_job()
    except UpdateFailed as exc:
        _status("failed", started_at, finished_at=_now(), error=str(exc))
        log_event(logger, logging.ERROR, "job.failed", error=str(exc))
        sys.exit(1)
    except Exception as exc:  # the status must never stay "running"
        _status("failed", started_at, finished_at=_now(), error=f"{type(exc).__name__}: {exc}")
        logger.critical("job.failed", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
