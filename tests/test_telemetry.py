import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from deep_financial.core import telemetry
from deep_financial.core.telemetry import record_usage, start_request, timed


def usage(prompt, completion=0):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def test_summary_adds_tokens_and_cost():
    tracker = start_request()
    record_usage("classify", "gpt-4o-mini", usage(1000, 100))
    record_usage(
        "rerank", "gpt-4o-mini-2024-07-18", usage(2000, 50)
    )  # dated name still has a price
    record_usage("embed", "text-embedding-3-small", usage(500))  # embeddings: no completion tokens
    s = tracker.summary()
    assert s["llm_calls"] == 3
    assert (s["prompt_tokens"], s["completion_tokens"], s["total_tokens"]) == (3500, 150, 3650)
    assert s["tokens_by_stage"]["rerank"] == {
        "calls": 1,
        "prompt_tokens": 2000,
        "completion_tokens": 50,
    }
    # 1000*0.15 + 100*0.60 + 2000*0.15 + 50*0.60 + 500*0.02, per million
    assert s["cost_usd"] == round((150 + 60 + 300 + 30 + 10) / 1e6, 6)


def test_unknown_model_has_no_cost_instead_of_a_guess():
    tracker = start_request()
    record_usage("answer", "some-new-model", usage(100, 10))
    record_usage("classify", "gpt-4o-mini", usage(100, 10))
    assert tracker.summary()["cost_usd"] is None


def test_timed_adds_up_and_without_tracker_nothing_happens():
    tracker = start_request()
    with timed("route"):
        pass
    with timed("route"):
        pass
    assert tracker.summary()["latency_seconds"].keys() == {"route"}

    telemetry._current.set(None)
    with timed("route"):  # no tracker: must not fail
        pass
    record_usage("answer", "gpt-4o-mini", usage(1, 1))  # no tracker: must not fail


def test_threads_need_a_copy_of_the_callers_context():
    tracker = start_request()

    def work(_):
        record_usage("rerank", "gpt-4o-mini", usage(10, 1))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(work, range(3)))  # a plain pool does not see the tracker
        assert tracker.summary()["llm_calls"] == 0
        contexts = [contextvars.copy_context() for _ in range(3)]
        list(pool.map(lambda ctx: ctx.run(work, None), contexts))
    assert tracker.summary()["llm_calls"] == 3


def test_to_thread_keeps_the_tracker_and_requests_do_not_mix():
    async def request(n):
        tracker = start_request()
        await asyncio.to_thread(record_usage, "answer", "gpt-4o-mini", usage(n))
        await asyncio.sleep(0)
        return tracker.summary()["prompt_tokens"]

    async def main():
        return await asyncio.gather(request(1), request(20), request(300))

    assert asyncio.run(main()) == [1, 20, 300]
