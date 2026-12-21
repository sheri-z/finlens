from deep_financial.model.domain import Comparison
from deep_financial.service.comparison import parse_comparison, pick, sub_question

QUESTION = (
    "Which of the companies had the lowest total assets in EUR at the end of the period "
    'listed in annual report: "A", "B"? If data for the company is not available, exclude it.'
)


def test_parse_comparison_reads_direction_metric_and_currency():
    assert parse_comparison(QUESTION) == Comparison("lowest", "total assets", "EUR")
    assert parse_comparison(
        QUESTION.replace("lowest", "highest").replace("total assets", "net income")
    )
    assert parse_comparison("Did AA Limited announce a share buyback plan?") is None


def test_sub_question_names_one_company_and_the_currency():
    text = sub_question(Comparison("lowest", "total assets", "EUR"), "Datalogic")
    assert (
        text == "What was the Total assets (in EUR) for Datalogic according to the annual report?"
    )


def test_pick_ignores_n_a_and_chooses_by_direction():
    values = {"A": 50, "B": "N/A", "C": 20.5}
    assert pick(Comparison("lowest", "x", "EUR"), values) == "C"
    assert pick(Comparison("highest", "x", "EUR"), values) == "A"


def test_pick_returns_none_when_no_company_has_a_number():
    assert pick(Comparison("lowest", "x", "EUR"), {"A": "N/A", "B": "N/A"}) is None


def test_pick_does_not_treat_a_boolean_as_a_number():
    assert pick(Comparison("lowest", "x", "EUR"), {"A": False, "B": 5}) == "B"


def test_in_currency_skips_reports_in_another_currency():
    from deep_financial.model.domain import Company
    from deep_financial.service.comparison import in_currency

    comparison = Comparison("lowest", "total assets", "EUR")
    assert in_currency(Company("a" * 40, "A", currency="EUR"), comparison)
    assert in_currency(Company("a" * 40, "A", currency="eur"), comparison)
    assert not in_currency(Company("b" * 40, "B", currency="SEK"), comparison)
    assert in_currency(Company("c" * 40, "C"), comparison)  # currency unknown: ask the model
