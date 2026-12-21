import pytest

from deep_financial.evaluation.evaluate import (
    compare,
    error_source,
    reference_score,
    retrieval_score,
)

S = "a" * 40  # a report sha1


@pytest.mark.parametrize(
    "kind, gold, predicted, expected",
    [
        ("number", "214000000.0", 214000000, 1.0),
        ("number", "214000000.0", 215000000, 1.0),  # within 1%
        ("number", "214000000.0", 220000000, 0.0),
        ("number", "N/A", "N/A", 1.0),
        ("number", "N/A", 0, 0.0),
        ("number", "0.27", "N/A", 0.0),
        ("boolean", "False", False, 1.0),
        ("boolean", "True", False, 0.0),
        ("name", "Ernst & Young LLP", "ernst & young llp ", 1.0),
        ("names", "a,b", ["A", "B"], 1.0),
        ("names", "a,b", ["a", "c"], 1 / 3),  # Jaccard
    ],
)
def test_compare(kind, gold, predicted, expected):
    assert compare(kind, gold, predicted) == pytest.approx(expected)


def test_reference_score():
    pools = [[f"{S}:37"], [f"{S}:12", f"{S}:13"]]
    assert reference_score([f"{S}:37", f"{S}:12"], pools) == 1.0
    assert reference_score([f"{S}:37"], pools) == 0.75  # one pool missed
    assert reference_score([f"{S}:37", f"{S}:12", f"{S}:99"], pools) == pytest.approx(0.9)
    assert reference_score([], []) == 1.0  # N/A answer, no gold pages
    assert reference_score([f"{S}:5"], []) == pytest.approx(0.9)


def question(*pools):
    return {"gold_reference_pools": [[{"sha1": S, "page": p} for p in pool] for pool in pools]}


def test_retrieval_score():
    r = retrieval_score(question([37], [12, 13]), [15, 37, 2, 13])
    assert r["first_gold_rank"] == 2
    assert r["hit@1"] == 0.0 and r["hit@10"] == 1.0
    assert r["mrr"] == 0.5
    assert r["pool_recall"] == 1.0
    assert retrieval_score(question([16]), [2, 33])["mrr"] == 0.0
    assert retrieval_score(question(), [1, 2]) is None  # no gold pages


def test_error_source():
    assert error_source({"value": 1.0}, None) is None
    assert error_source({"value": 0.0}, {"hit@10": 0.0}) == "retrieval"
    assert error_source({"value": 0.0}, {"hit@10": 1.0}) == "generation"
    assert error_source({"value": 0.0}, None) == "generation"  # gold N/A answered wrongly


def test_percentile_interpolates():
    from deep_financial.evaluation.evaluate import percentile

    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4, 5], 100) == 5


def test_usage_totals_summarises_requests():
    from deep_financial.evaluation.evaluate import usage_totals

    def usage(seconds, tokens, cost):
        return {
            "usage": {
                "latency_seconds": {"total": seconds},
                "total_tokens": tokens,
                "cost_usd": cost,
            }
        }

    t = usage_totals([usage(10, 100, 0.01), usage(20, 300, 0.03)])
    assert t["latency_seconds"]["p50"] == 15
    assert t["total_tokens"]["sum"] == 400
    assert t["cost_usd"] == 0.04
    assert usage_totals([usage(1, 1, None)])["cost_usd"] is None
    assert usage_totals([{}]) is None
