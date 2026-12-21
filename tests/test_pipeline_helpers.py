"""Pure helpers from the offline pipeline and the API."""

from pathlib import Path

import pytest
from fastapi import HTTPException

from deep_financial.pipeline.clean import clean_text, quality
from deep_financial.pipeline.download import company_of, parse_reference
from deep_financial.pipeline.tag import same_company, strip_legal_suffix


def test_parse_reference_converts_to_1_based_pages():
    assert parse_reference("abc:15") == {"sha1": "abc", "page": 16}


def test_company_of_names_exactly_one_company():
    companies = {"a" * 40: "AA Limited", "b" * 40: "Incyte Corporation", "c" * 40: "Incyte"}
    assert company_of("Did AA Limited pay a dividend?", companies) == "a" * 40
    assert company_of("did aa limited pay a dividend?", companies) == "a" * 40  # ignores case
    # the longer name wins and its match is cut out, so "Incyte" is not counted again
    assert company_of("Revenue of Incyte Corporation?", companies) == "b" * 40
    assert company_of("Which has more cash: AA Limited or Incyte?", companies) is None  # two
    assert company_of("What is Apple's revenue?", companies) is None  # none
    assert company_of("Is AAA Limited rated?", {"a" * 40: "AA Limited"}) is None  # whole words


def test_clean_text():
    text = "Risk Factors ........ 16   \n\n\n\nNext"
    assert clean_text(text) == "Risk Factors 16\n\nNext"


def test_clean_text_removes_control_and_symbol_font_characters():
    # control characters, private-use symbol-font glyphs and the replacement character
    # come from PDF symbol fonts; they carry no information
    dirty = (
        "- 36 \x07Health, safety\nRisk trend \uf070 | Impact\n- [ ] \ufffd TRANSITION REPORT\x08\n"
    )
    clean = "- 36 Health, safety\nRisk trend  | Impact\n- [ ]  TRANSITION REPORT"
    assert clean_text(dirty) == clean
    # ordinary whitespace and non-ASCII text are kept
    assert clean_text("Revenue:\t£214m\n\n\u00e9") == "Revenue:\t£214m\n\n\u00e9"


def test_quality_flags_garbled_text():
    assert quality("The company reported strong revenue growth.")["vowelless_share"] == 0
    assert quality("Xkrp qgs wvbn tthk")["vowelless_share"] > 0.5
    assert quality("GLYPH<123> text")["glyph_artifacts"] == 1


def test_company_names():
    assert same_company("HCA Healthcare", "HCA Healthcare, Inc.")
    assert not same_company("HCA Healthcare", "AA Limited")
    assert strip_legal_suffix("Wheeler Real Estate Investment Trust, Inc.") == (
        "Wheeler Real Estate Investment Trust"
    )
    assert strip_legal_suffix("AA") == "AA"  # never strips the whole name


def test_rate_limiter(monkeypatch):
    from deep_financial import config
    from deep_financial.router.deps import Limiter

    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    monkeypatch.setenv("DAILY_REQUEST_LIMIT", "3")
    config.get_settings.cache_clear()
    try:
        limiter = Limiter()
        limiter.check("ip-a")
        limiter.check("ip-a")
        with pytest.raises(HTTPException) as per_minute:
            limiter.check("ip-a")
        assert per_minute.value.status_code == 429
        limiter.check("ip-b")
        with pytest.raises(HTTPException, match="daily"):
            limiter.check("ip-c")
    finally:
        config.get_settings.cache_clear()


def test_routing_names_drop_generic_headings():
    from deep_financial.pipeline.tag import routing_names
    from deep_financial.schema import DocumentMetadata

    meta = DocumentMetadata.model_construct(
        company_name="Annual Report", aliases=["MongoDB", "NYSE American"]
    )
    assert routing_names("MongoDB, Inc.", meta) == ["MongoDB, Inc.", "MongoDB"]


def test_unit_hints_find_table_units():
    from deep_financial.service.answering import unit_hints

    text = (
        "Balance sheet (abridged) € million | 2022 |\nTotal assets | 59,245 |\n"
        "Financial Position ($ in millions) | 2022"
    )
    assert unit_hints(text) == ["€ million", "($ in millions)"]
    assert unit_hints("Revenue grew to 5 percent in the year.") == []


def test_reconcile_units_fixes_the_scale_the_model_forgot():
    from deep_financial.service.answering import reconcile_units

    said = "Total assets were EUR 59,245 million, so no adjustment is needed."
    assert reconcile_units(59245000, said) == 59_245_000_000
    assert reconcile_units(59245, said) == 59_245_000_000
    assert reconcile_units(16593600, "Total assets of $16,593.6 million") == 16_593_600_000


def test_reconcile_units_leaves_correct_or_unrelated_values_alone():
    from deep_financial.service.answering import reconcile_units

    said = "Revenue was 873,782 thousand. Net profit was 12 million."
    assert reconcile_units(873782000, said) == 873782000  # already right
    assert reconcile_units(5000000, said) == 5000000  # no matching digits
    assert reconcile_units("N/A", said) == "N/A"
    assert reconcile_units(True, said) is True


def test_project_root_is_found_by_pyproject_not_by_a_fixed_depth(tmp_path):
    from deep_financial.paths import PROJECT_ROOT, find_project_root

    # checkout layout: <root>/src/package/module.py
    (tmp_path / "pyproject.toml").write_text("")
    module = tmp_path / "src" / "package" / "module.py"
    module.parent.mkdir(parents=True)
    module.write_text("")
    assert find_project_root(module) == tmp_path
    # container layout: <root>/.venv/lib/python3.12/site-packages/package/module.py
    installed = (
        tmp_path / ".venv" / "lib" / "python3.12" / "site-packages" / "package" / "module.py"
    )
    installed.parent.mkdir(parents=True)
    installed.write_text("")
    assert find_project_root(installed) == tmp_path
    # this very checkout
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_with_no_pyproject_the_working_directory_is_used(tmp_path, monkeypatch):
    from deep_financial.paths import find_project_root

    monkeypatch.chdir(tmp_path)
    lonely = tmp_path / "x" / "y.py"
    lonely.parent.mkdir()
    lonely.write_text("")
    assert find_project_root(lonely) == Path.cwd()
