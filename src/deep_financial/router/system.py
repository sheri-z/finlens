"""Endpoints about the service itself: health, company list, reloading the knowledge base."""

import logging

from fastapi import APIRouter, Depends

from deep_financial.core.log import log_event
from deep_financial.router.deps import require_api_key
from deep_financial.schema import CompanyInfo
from deep_financial.service import retrieval, routing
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
def reload_knowledge_base() -> dict:
    """Load the knowledge base from disk again, after `pipeline.update` changed it."""
    routing.clear_cache()
    retrieval.clear_caches()
    count = len(companies())  # fails here, not in the next question, if metadata.json is broken
    log_event(logger, logging.INFO, "reload.ok", companies=count)
    return {"companies": count}
