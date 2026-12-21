"""Token usage, cost and stage latency of one request.

The workflow starts a Tracker for each request (`start_request`). Every OpenAI call reports its
usage with `record_usage`, and the workflow nodes time themselves with `timed`. Both are no-ops
when no request is being tracked, so scripts such as the evaluation run unchanged.

The tracker lives in a ContextVar, so concurrent requests do not mix. Threads started by
`asyncio.to_thread` inherit it; threads in a ThreadPoolExecutor do not, so code that fans out to a
pool must run each task in a copy of the caller's context (see `retrieve.rerank`).

Prices are the published list prices in USD per million tokens at the time of writing; edit
PRICES_PER_MILLION when they change. A model that is not listed has no cost (None), not a guess.
"""

import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

# (input, output) USD per million tokens
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
}


def price_of(model: str) -> tuple[float, float] | None:
    for name, price in PRICES_PER_MILLION.items():
        if model.startswith(name):  # also matches dated names like gpt-4o-mini-2024-07-18
            return price
    return None


class Tracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: list[tuple[str, str, int, int]] = []  # stage, model, prompt, completion
        self._seconds: dict[str, float] = defaultdict(float)

    def add_usage(self, stage: str, model: str, prompt: int, completion: int) -> None:
        with self._lock:
            self._calls.append((stage, model, prompt, completion))

    def add_seconds(self, stage: str, seconds: float) -> None:
        with self._lock:
            self._seconds[stage] += seconds

    def summary(self) -> dict:
        with self._lock:
            calls, seconds = list(self._calls), dict(self._seconds)
        by_stage: dict[str, dict[str, int]] = {}
        cost: float | None = 0.0
        for stage, model, prompt, completion in calls:
            entry = by_stage.setdefault(
                stage, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            )
            entry["calls"] += 1
            entry["prompt_tokens"] += prompt
            entry["completion_tokens"] += completion
            price = price_of(model)
            if price is None or cost is None:
                cost = None
            else:
                cost += (prompt * price[0] + completion * price[1]) / 1e6
        prompt_total = sum(c[2] for c in calls)
        completion_total = sum(c[3] for c in calls)
        return {
            "llm_calls": len(calls),
            "prompt_tokens": prompt_total,
            "completion_tokens": completion_total,
            "total_tokens": prompt_total + completion_total,
            "cost_usd": None if cost is None else round(cost, 6),
            "tokens_by_stage": by_stage,
            "latency_seconds": {k: round(v, 3) for k, v in seconds.items()},
        }


_current: ContextVar[Tracker | None] = ContextVar("tracker", default=None)


def start_request() -> Tracker:
    tracker = Tracker()
    _current.set(tracker)
    return tracker


def record_usage(stage: str, model: str, usage) -> None:
    """Record the `usage` object of an OpenAI response (chat or embeddings)."""
    tracker = _current.get()
    if tracker is None or usage is None:
        return
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0  # embeddings have none
    tracker.add_usage(stage, model, prompt, completion)


@contextmanager
def timed(stage: str):
    tracker = _current.get()
    start = time.perf_counter()
    try:
        yield
    finally:
        if tracker is not None:
            tracker.add_seconds(stage, time.perf_counter() - start)
