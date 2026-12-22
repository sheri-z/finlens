"""Endpoints about the service itself: health, company list, reloading the knowledge base."""

import logging
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Response

from finlens.core.log import log_event
from finlens.router.deps import require_api_key
from finlens.schema import CompanyInfo, ReloadResponse, UpdateStatus
from finlens.service import knowledge_base, vector_store
from finlens.service.routing import companies

router = APIRouter()
logger = logging.getLogger("finlens.system")


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/ready")
def ready() -> dict:
    """Can the service answer? Reads the company list and opens the vector database (no OpenAI).

    /health only says the process is up. This one is for a deployment check: it fails with 503 when
    the database is missing, locked or empty.
    """
    try:
        known = companies()
        hits = vector_store.warm(known[0].sha1)
        stored = vector_store.stored_reports()
    except Exception as exc:
        log_event(logger, logging.ERROR, "ready.failed", error=f"{type(exc).__name__}: {exc}")
        raise HTTPException(503, "the knowledge base is not ready") from None
    if not stored:
        raise HTTPException(503, "the vector database has no reports")
    if hits == 0:
        log_event(logger, logging.CRITICAL, "ready.failed", error="a search returned nothing")
        raise HTTPException(503, "the vector database returns no results")
    return {"status": "ok", "companies": len(known), "vector_reports": len(stored)}


@router.get("/companies", dependencies=[Depends(require_api_key)])
def list_companies() -> list[CompanyInfo]:
    return [CompanyInfo(name=c.name, sha1=c.sha1) for c in companies()]


@router.post("/reload", dependencies=[Depends(require_api_key)])
def reload_knowledge_base(response: Response, parse: bool = False) -> ReloadResponse | UpdateStatus:
    """Make the running service use the knowledge base on disk.

    Without `parse`, the files are read again (fast). With `parse=true`, reports that are new or
    changed on disk are parsed, cleaned, tagged and indexed in the background, and the service
    reloads when that is done. Follow it with GET /reload/status.
    """
    if not parse:
        count = knowledge_base.reload()
        log_event(logger, logging.INFO, "reload.ok", companies=count)
        return ReloadResponse(companies=count)
    if not knowledge_base.parsing_available():
        raise HTTPException(501, "this installation cannot parse PDFs (Docling is not installed)")
    if not knowledge_base.start_update():
        raise HTTPException(409, "an update is already running")
    response.status_code = 202
    return UpdateStatus(**asdict(knowledge_base.get_status()))


@router.get("/reload/status", dependencies=[Depends(require_api_key)])
def update_status() -> UpdateStatus:
    return UpdateStatus(**asdict(knowledge_base.get_status()))
