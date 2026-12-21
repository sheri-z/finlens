import pytest

from deep_financial.service.routing import route


@pytest.mark.usefixtures("routing_metadata")
@pytest.mark.parametrize(
    "question, expected",
    [
        ("Did AA Limited announce any new product launches?", ["AA Limited"]),
        ("What did NYSE: HCA report?", ["HCA Healthcare, Inc."]),
        ("hca healthcare revenue", ["HCA Healthcare, Inc."]),  # long names ignore case
        (
            "Compare HCA and Albany International revenue",
            ["HCA Healthcare, Inc.", "Albany International Corp."],
        ),
        ("Is the AAA rating relevant for Saab?", []),  # 'AA' only as a whole word
        ("the company will maintain its strategy", []),  # short tickers are case-sensitive
        ("What is Apple's revenue?", []),
    ],
)
def test_route(question, expected):
    assert [c.name for c in route(question)] == expected


@pytest.mark.usefixtures("routing_metadata")
def test_longer_name_wins_over_its_ticker():
    # "AA" inside "AA Limited" must not count as a second match
    assert len(route("AA Limited and AA Limited again")) == 1
