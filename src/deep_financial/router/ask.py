"""POST /ask: answer a question from the knowledge base, or from the web as a fallback."""

import asyncio
import logging
import time
import uuid

import openai
from fastapi import APIRouter, Depends, HTTPException

from deep_financial.config import get_settings
from deep_financial.core.log import log_event, set_request_id
from deep_financial.router.deps import rate_limit, require_api_key
from deep_financial.schema import AskRequest, AskResponse, PageReference, Usage, WebSource
from deep_financial.service.routing import companies
from deep_financial.service.workflow import run

router = APIRouter()
logger = logging.getLogger("deep_financial.ask")
ASK_TIMEOUT_SECONDS = 120


def openai_is_unusable(exc: Exception) -> bool:
    """True when every request will fail until someone acts: a bad or expired key, or no credit.

    A plain rate limit (429 for too many requests per minute) clears by itself and is only an
    error; "no credits remaining" and "quota exceeded" are not.
    """
    if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
        return True
    if isinstance(exc, openai.RateLimitError):
        text = str(exc).lower()
        return (
            "no credits" in text
            or "insufficient_quota" in text
            or "exceeded your current quota" in text
        )
    return False


def page_reference(ref: dict, default_company: str | None) -> PageReference:
    """A cited page with its company. A comparison answer cites pages of several reports,
    so the company comes from the report's sha1, not from the answer."""
    names = {c.sha1: c.name for c in companies()}
    return PageReference(
        company=names.get(ref["sha1"]) or default_company or ref["sha1"], page=ref["page"]
    )


def build_response(request_id: str, question: str, state: dict, seconds: float) -> AskResponse:
    """Shape the result of the workflow for the caller. Internal fields stay out."""
    answer = state["answer"]
    return AskResponse(
        request_id=request_id,
        question=question,
        kind=state["kind"],
        kind_detected=state.get("kind_detected", False),
        answer=answer.value,
        source=answer.source,
        company=answer.company,
        references=[page_reference(r, answer.company) for r in answer.references],
        web_sources=[WebSource(**s) for s in answer.web_sources],
        reasoning_summary=answer.reasoning_summary,
        fallback_reason=state.get("fallback_reason"),
        trace=state["trace"],
        usage=Usage(**state["usage"]),
        seconds=seconds,
    )


def log_success(base: dict, state: dict, seconds: float) -> None:
    answer, usage = state["answer"], state["usage"]
    log_event(
        logger,
        logging.INFO,
        "ask.ok",
        **base,
        kind=state["kind"],
        kind_detected=state.get("kind_detected", False),
        source=answer.source,
        company=answer.company,
        fallback_reason=state.get("fallback_reason"),
        seconds=seconds,
        latency_seconds=usage["latency_seconds"],
        tokens={
            k: usage[k] for k in ("llm_calls", "prompt_tokens", "completion_tokens", "total_tokens")
        },
        cost_usd=usage["cost_usd"],
        cited_pages=[{"sha1": r["sha1"], "page": r["page"]} for r in answer.references],
        evidence=answer.evidence,
    )


@router.post("/ask", dependencies=[Depends(require_api_key), Depends(rate_limit)])
async def ask(body: AskRequest) -> AskResponse:
    request_id = uuid.uuid4().hex[:12]
    set_request_id(request_id)
    start = time.perf_counter()
    base = {
        "question_chars": len(body.question),
        "question": body.question if get_settings().log_questions else None,
    }
    try:
        state = await asyncio.wait_for(run(body.question, body.kind), ASK_TIMEOUT_SECONDS)
    except TimeoutError:
        log_event(
            logger,
            logging.ERROR,
            "ask.timeout",
            **base,
            seconds=round(time.perf_counter() - start, 2),
        )
        raise HTTPException(504, "the question took too long to answer") from None
    except Exception as exc:
        # the client gets a plain "internal error"; the traceback is in the log line
        level = logging.CRITICAL if openai_is_unusable(exc) else logging.ERROR
        event = "openai.unusable" if level == logging.CRITICAL else "ask.error"
        logger.log(
            level,
            event,
            exc_info=True,
            extra={
                "fields": {
                    **base,
                    "error": type(exc).__name__,
                    "seconds": round(time.perf_counter() - start, 2),
                }
            },
        )
        raise
    seconds = round(time.perf_counter() - start, 1)
    log_success(base, state, seconds)
    return build_response(request_id, body.question, state, seconds)
