import pytest
from starlette.requests import Request

from deep_financial.config import get_settings
from deep_financial.router import ask, deps


def make_request(headers: dict[str, str]) -> Request:
    scope = {
        "type": "http",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("10.0.0.5", 1234),
    }
    return Request(scope)


@pytest.fixture
def host(monkeypatch):
    def set_host(value: str) -> None:
        monkeypatch.setattr(get_settings(), "api_host", value)

    return set_host


def test_tunnel_header_is_used_on_loopback(host):
    host("127.0.0.1")
    assert deps.client_ip(make_request({"cf-connecting-ip": "203.0.113.9"})) == "203.0.113.9"


def test_header_is_ignored_when_the_server_is_reachable_directly(host):
    host("0.0.0.0")
    assert deps.client_ip(make_request({"cf-connecting-ip": "203.0.113.9"})) == "10.0.0.5"


def test_page_reference_uses_the_company_of_the_cited_report(routing_metadata):
    ref = {"sha1": "bb" * 20, "page": 7}
    assert ask.page_reference(ref, None).company == "HCA Healthcare, Inc."
    assert ask.page_reference(ref, "Someone Else").company == "HCA Healthcare, Inc."
    unknown = {"sha1": "dd" * 20, "page": 1}
    assert ask.page_reference(unknown, "Fallback Inc.").company == "Fallback Inc."
