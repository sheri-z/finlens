from deep_financial.evaluation.grounding import is_grounded

PAGE = "| Total assets | 59,245 | 38,113 |\nChief Financial Officer: Jane Doe"


def test_number_matches_digits_whatever_the_scale():
    assert is_grounded("number", 59_245_000_000, [PAGE]) is True
    assert is_grounded("number", 59_245, [PAGE]) is True
    assert is_grounded("number", 71_296_000, [PAGE]) is False


def test_name_must_appear_on_the_page():
    assert is_grounded("name", "Jane Doe", [PAGE]) is True
    assert is_grounded("names", ["Chief Financial Officer", "Chief Legal Officer"], [PAGE]) is False


def test_unchecked_answers_return_none():
    assert is_grounded("number", "N/A", [PAGE]) is None
    assert is_grounded("boolean", True, [PAGE]) is None
    assert is_grounded("number", 12, [PAGE]) is None  # too few digits to mean anything
    assert is_grounded("number", 59_245, []) is None  # nothing cited
