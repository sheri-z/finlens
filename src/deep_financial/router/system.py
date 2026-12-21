"""Endpoints about the service itself: health, company list, reloading the knowledge base."""

import logging
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Response

from deep_financial.core.log import log_event
from deep_financial.router.deps import require_api_key
from deep_financial.schema import CompanyInfo, ReloadResponse, UpdateStatus
from deep_financial.service import knowledge_base
from deep_financial.service.routing import companies

router = APIRouter()
logger = logging.getLogger("deep_financial.system")


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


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
