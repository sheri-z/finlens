import json
import logging

import httpx
import openai
import pytest

from deep_financial.core.log import JsonFormatter, log_event, set_request_id
from deep_financial.model.domain import RetrievedPage
from deep_financial.router.ask import openai_is_unusable
from deep_financial.service.answering import build_evidence


@pytest.fixture
def lines():
    """Capture what a logger writes, as parsed JSON lines."""
    captured: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            captured.append(self.format(record))

    logger = logging.getLogger("deep_financial.test_capture")
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = Capture()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    yield logger, lambda: [json.loads(line) for line in captured]
    set_request_id(None)


def test_a_line_has_level_event_and_fields(lines):
    logger, read = lines
    log_event(logger, logging.INFO, "route.ok", company="AA Limited")
    line = read()[0]
    assert line["level"] == "INFO"
    assert line["event"] == "route.ok"
    assert line["company"] == "AA Limited"
    assert line["logger"] == "test_capture"
    assert "request_id" not in line


def test_the_request_id_is_added_to_every_line_of_the_request(lines):
    logger, read = lines
    set_request_id("abc123")
    log_event(logger, logging.INFO, "a")
    log_event(logger, logging.WARNING, "b")
    assert [line["request_id"] for line in read()] == ["abc123", "abc123"]
    assert [line["level"] for line in read()] == ["INFO", "WARNING"]


def test_an_exception_is_written_into_the_line(lines):
    logger, read = lines
    try:
        raise ValueError("boom")
    except ValueError:
        logger.error("ask.error", exc_info=True, extra={"fields": {"error": "ValueError"}})
    line = read()[0]
    assert line["level"] == "ERROR"
    assert "ValueError: boom" in line["exception"]


def test_evidence_lists_chunk_ids_scores_and_what_was_cited():
    pages = [
        RetrievedPage("a" * 40, 61, "text", 0.5, llm_score=0.9, chunk_ids=[10, 11]),
        RetrievedPage("a" * 40, 7, "text", 0.4, llm_score=None, chunk_ids=[3]),
    ]
    evidence = build_evidence(pages, cited=[61])
    assert evidence[0] == {
        "sha1": "a" * 40,
        "page": 61,
        "chunk_ids": [10, 11],
        "vector": 0.5,
        "llm": 0.9,
        "cited": True,
    }
    assert evidence[1]["cited"] is False
    assert evidence[1]["llm"] is None


def make_error(cls, status, message):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status, request=request, json={"error": {"message": message}})
    return cls(message, response=response, body=None)


def test_a_bad_key_or_no_credit_is_critical_but_a_busy_minute_is_not():
    assert openai_is_unusable(make_error(openai.AuthenticationError, 401, "key expired"))
    no_credit = make_error(openai.RateLimitError, 429, "You have no credits remaining.")
    assert openai_is_unusable(no_credit)
    busy = make_error(openai.RateLimitError, 429, "Rate limit reached for requests per min")
    assert not openai_is_unusable(busy)
    assert not openai_is_unusable(ValueError("anything else"))


def test_trace_reads_only_the_lines_of_one_request(tmp_path):
    from deep_financial.evaluation.trace import read_request

    log = tmp_path / "requests.jsonl"
    log.write_text(
        "\n".join(
            [
                json.dumps({"request_id": "a", "event": "route.ok"}),
                "a line that is not json",
                json.dumps({"request_id": "b", "event": "route.ok"}),
                json.dumps({"request_id": "a", "event": "ask.ok"}),
            ]
        )
    )
    assert [line["event"] for line in read_request(log, "a")] == ["route.ok", "ask.ok"]
    assert read_request(log, "zzz") == []
