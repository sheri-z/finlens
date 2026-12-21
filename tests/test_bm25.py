from deep_financial.service.bm25 import BM25, rrf, tokenize


def test_tokenize_lowercases_and_splits_numbers():
    assert tokenize("Net Income: 1,234.5") == ["net", "income", "1", "234", "5"]


def test_bm25_ranks_exact_term_first():
    docs = ["revenue grew in the year", "the dividend per share was 0.25", "staff costs rose"]
    assert BM25(docs).top("dividend per share", 3)[0][0] == 1


def test_bm25_drops_documents_without_a_match():
    assert BM25(["alpha", "beta"]).top("gamma", 5) == []


def test_bm25_rare_term_outweighs_common_term():
    docs = ["the the the report", "the report", "the zebra report"]
    assert BM25(docs).top("zebra report", 3)[0][0] == 2


def test_rrf_rewards_agreement():
    merged = rrf([[1, 2, 3], [3, 2, 9]])
    assert {i for i, _ in merged[:2]} == {2, 3}
    assert dict(merged)[2] > dict(merged)[1]


def test_keyword_query_drops_company_name_and_template():
    from deep_financial.service.bm25 import keyword_query

    q = (
        "Did Incitec Pivot Limited detail any restructuring plans in the latest filing? "
        "If there is no mention, return False."
    )
    assert keyword_query(q, ("Incitec Pivot Limited", "Incitec Pivot")) == "restructuring plans"
