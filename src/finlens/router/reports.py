"""Add, replace and remove a report through the API: POST /reports, DELETE /reports/{sha1}.

The same job as `pipeline.update`, for a service that is already running. The upload is parsed,
cleaned, tagged and indexed in the background (follow it with GET /reload/status), and the service
reloads when it is done. Parsing needs Docling, which the container image leaves out, so on a
deployment built from that image these endpoints answer 501.
"""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Response, UploadFile

from finlens.pipeline.update import ReportNotFound
from finlens.router.deps import rate_limit, require_api_key
from finlens.schema import Industry, ReportAccepted, UpdateStatus
from finlens.service import knowledge_base

router = APIRouter()
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # the largest report of the benchmark is about 10 MB


def require_parser() -> None:
    if not knowledge_base.parsing_available():
        raise HTTPException(501, "this installation cannot parse PDFs (Docling is not installed)")


@router.post(
    "/reports",
    status_code=202,
    dependencies=[Depends(require_api_key), Depends(rate_limit), Depends(require_parser)],
)
async def add_report(
    file: UploadFile,
    name: Annotated[
        str, Form(min_length=2, max_length=200, description="Company name as questions spell it")
    ],
    currency: Annotated[
        str, Form(pattern="^[A-Za-z]{3}$", description="Currency of the report, e.g. EUR")
    ],
    industry: Annotated[Industry, Form()],
    replaces: Annotated[
        str | None, Form(description="sha1 prefix of the report this one replaces")
    ] = None,
) -> ReportAccepted:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"the file is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "the file is not a PDF")
    try:
        sha1 = knowledge_base.add_report(data, name.strip(), currency.upper(), industry, replaces)
    except knowledge_base.UpdateRunning:
        raise HTTPException(409, "an update is already running") from None
    except ReportNotFound as exc:
        raise HTTPException(404, str(exc)) from None
    return ReportAccepted(sha1=sha1, update=UpdateStatus(**asdict(knowledge_base.get_status())))


@router.delete("/reports/{sha1}", dependencies=[Depends(require_api_key)])
def remove_report(sha1: str, response: Response) -> dict:
    try:
        removed = knowledge_base.remove_report(sha1)
    except knowledge_base.UpdateRunning:
        raise HTTPException(409, "an update is running, try again when it is done") from None
    except ReportNotFound as exc:
        raise HTTPException(404, str(exc)) from None
    return {"removed": removed}
