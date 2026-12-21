"""What every protected endpoint needs: the API key check and the request limits.

Used as FastAPI dependencies: `Depends(require_api_key)` and `Depends(rate_limit)`.
"""

import logging
import secrets
import time
from collections import defaultdict, deque
from datetime import date
from typing import Annotated

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from deep_financial.config import get_settings
from deep_financial.core.log import log_event

logger = logging.getLogger("deep_financial.access")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def require_api_key(request: Request, key: Annotated[str | None, Security(api_key_header)]) -> None:
    expected = get_settings().api_key.get_secret_value()
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        log_event(
            logger,
            logging.WARNING,
            "auth.rejected",
            path=request.url.path,
            key_given=bool(key),
            ip=client_ip(request),
        )
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")


def client_ip(request: Request) -> str:
    # Behind a Cloudflare tunnel every request comes from 127.0.0.1; Cloudflare passes the
    # real client address in this header. That only holds while the server listens on the
    # loopback address, so nobody can reach it without the tunnel. On any other address
    # (a container) the header comes straight from the client and could be faked to dodge
    # the limit, so it is ignored and the limit applies to the address of the connection.
    peer = request.client.host if request.client else "unknown"
    if get_settings().api_host in LOOPBACK_HOSTS:
        return request.headers.get("cf-connecting-ip") or peer
    return peer


class Limiter:
    """Requests per minute per address and requests per day in total, counted in memory."""

    def __init__(self) -> None:
        self.recent: dict[str, deque[float]] = defaultdict(deque)
        self.day = date.today()
        self.today = 0

    def check(self, ip: str) -> None:
        settings = get_settings()
        now = time.monotonic()
        window = self.recent[ip]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= settings.rate_limit_per_minute:
            raise HTTPException(429, "rate limit exceeded, try again in a minute")
        if date.today() != self.day:
            self.day, self.today = date.today(), 0
        if self.today >= settings.daily_request_limit:
            raise HTTPException(429, "daily request limit reached")
        window.append(now)
        self.today += 1


limiter = Limiter()


def rate_limit(request: Request) -> None:
    ip = client_ip(request)
    try:
        limiter.check(ip)
    except HTTPException as exc:
        log_event(logger, logging.WARNING, "rate_limit.rejected", ip=ip, reason=exc.detail)
        raise
