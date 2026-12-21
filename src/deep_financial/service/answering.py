"""Answer a question from retrieved pages, with a prompt chosen by answer type.

Each answer type (name, number, boolean, names) has its own system prompt, example and
structured output schema. The schema makes the model reason step by step first, then
summarize, then list the pages it used, then give the final answer, in that order.

Page references are checked against the retrieved pages: pages the model cites but never
saw are dropped. (The original also padded references to at least 2 pages, a scoring
tactic for the competition, which is left out here.)

Usage:
    uv run python -m deep_financial.service.answering \
        --kind boolean "Did AA Limited announce new product launches?"
"""

import argparse
import logging
import re
from decimal import Decimal

from deep_financial.config import get_openai, get_settings
from deep_financial.core.log import log_event
from deep_financial.core.telemetry import record_usage, timed
from deep_financial.model.domain import Answer, RetrievedPage
from deep_financial.prompts import ANSWER_PROMPTS, ANSWER_USER_PROMPT
from deep_financial.schema import AnswerKind
from deep_financial.service.retrieval import retrieve
from deep_financial.service.routing import route

UNIT_PHRASE = re.compile(
    r"\([^)\n|]{0,20}\b(?:in\s+)?(?:thousands?|millions?|billions?)\b[^)\n|]{0,30}\)"
    r"|[€$£¥]\s*(?:in\s+)?(?:thousands?|millions?|billions?)\b"  # € million
    r"|\bin\s+(?:thousands?|millions?|billions?)\b",  # in millions
    re.IGNORECASE,
)


def unit_hints(text: str, limit: int = 3) -> list[str]:
    """Phrases such as "($ in millions)" or "€ million" found on a page.

    A table heading states the unit once, far from the rows. Models often miss it and read 16,593.6
    as thousands. Listing the phrases at the top of the page makes them hard to miss.
    """
    found = dict.fromkeys(" ".join(m.group(0).split()) for m in UNIT_PHRASE.finditer(text))
    return list(found)[:limit]


UNIT_FACTOR = {
    "thousand": Decimal(10) ** 3,
    "million": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9,
}
STATED_AMOUNT = re.compile(r"(\d[\d,]*\.?\d*)\s*(thousand|million|billion)\b", re.IGNORECASE)


def _digits(number: Decimal) -> str:
    """Significant digits without the position of the decimal point: 16593.6 and 16593600 match."""
    return format(number.normalize(), "f").replace(".", "").strip("0")


def reconcile_units(value, text: str):
    """Fix a final number whose scale disagrees with the amount the model quoted with its unit.

    The model often writes "total assets were €59,245 million, no adjustment needed" and then
    returns 59245000. If an amount with a unit in its own text has exactly the digits of the final
    number but another scale, the quoted amount times its unit is used. A number that already
    matches an amount in the text, or that shares no digits with any, is left alone.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value == 0:
        return value
    final = Decimal(str(value))
    candidates = []
    for match in STATED_AMOUNT.finditer(text):
        amount = Decimal(match[1].replace(",", "").rstrip("."))
        expected = amount * UNIT_FACTOR[match[2].lower()]
        if expected == final:
            return value  # already consistent with the text
        if _digits(amount) == _digits(final):
            candidates.append(expected)
    if not candidates:
        return value
    fixed = candidates[0]
    return int(fixed) if fixed == fixed.to_integral_value() else float(fixed)


def format_context(pages: list[RetrievedPage]) -> str:
    parts = []
    for p in pages:
        hints = unit_hints(p.text)
        note = f"(units stated on this page: {'; '.join(hints)})\n" if hints else ""
        parts.append(f'Text retrieved from page {p.page}: \n{note}"""\n{p.text}\n"""')
    return "\n\n---\n\n".join(parts)


def generate(question: str, kind: AnswerKind, pages: list[RetrievedPage]):
    system_prompt, schema = ANSWER_PROMPTS[kind]
    response = get_openai().chat.completions.parse(
        model=get_settings().answer_model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": ANSWER_USER_PROMPT.format(
                    context=format_context(pages), question=question
                ),
            },
        ],
        response_format=schema,
    )
    record_usage("answer", get_settings().answer_model, response.usage)
    return response.choices[0].message.parsed


logger = logging.getLogger("deep_financial.answering")


def build_evidence(pages: list[RetrievedPage], cited: list[int]) -> list[dict]:
    """What the answer was based on: every page the model saw, with the chunks that found it,
    its scores, and whether the answer cited it. A chunk id is the position of the chunk in
    `indexes/<sha1>.chunks.json`, so a log line leads back to the text."""
    return [
        {
            "sha1": p.sha1,
            "page": p.page,
            "chunk_ids": p.chunk_ids,
            "vector": round(p.vector_score, 3),
            "llm": None if p.llm_score is None else round(p.llm_score, 2),
            "cited": p.page in cited,
        }
        for p in pages
    ]


def answer(question: str, kind: AnswerKind) -> Answer:
    """Answer from the knowledge base only (used by the evaluation)."""
    companies = route(question)
    if len(companies) > 1:
        from deep_financial.service.comparison import (  # avoids a cycle
            answer_comparison,
            parse_comparison,
        )

        if parse_comparison(question):
            return answer_comparison(question, companies)
    pages = retrieve(question)
    if not pages:
        return Answer(
            question,
            kind,
            value=False if kind == "boolean" else "N/A",
            reasoning_summary="The question does not name a company in the knowledge base.",
        )
    return answer_from_pages(question, kind, pages, companies[0].name)


def correct_units(value, reasoning_summary: str, step_by_step_analysis: str):
    """`reconcile_units` on the model's own reasoning, and a warning when it changed the answer."""
    corrected = reconcile_units(value, reasoning_summary + "\n" + step_by_step_analysis)
    if corrected != value:
        log_event(
            logger,
            logging.WARNING,
            "answer.unit_corrected",
            model_answer=value,
            corrected=corrected,
        )
    return corrected


def answer_from_pages(
    question: str, kind: AnswerKind, pages: list[RetrievedPage], company: str
) -> Answer:
    with timed("answer"):
        result = generate(question, kind, pages)
    sha1 = pages[0].sha1
    retrieved = [p.page for p in pages]
    cited = list(dict.fromkeys(result.relevant_pages))  # dedupe, keep order
    if result.final_answer == "N/A":
        cited = []  # N/A means no page supports an answer (as in the original)
    value = result.final_answer
    if kind == "number":
        value = correct_units(value, result.reasoning_summary, result.step_by_step_analysis)
    dropped = [p for p in cited if p not in retrieved]
    if dropped:
        log_event(logger, logging.WARNING, "answer.dropped_pages", pages=dropped, company=company)
    log_event(
        logger,
        logging.INFO,
        "answer.ok",
        company=company,
        kind=kind,
        is_na=value == "N/A",
        cited_pages=[p for p in cited if p in retrieved],
    )
    return Answer(
        question=question,
        kind=kind,
        value=value,
        references=[{"sha1": sha1, "page": p} for p in cited if p in retrieved],
        reasoning_summary=result.reasoning_summary,
        step_by_step_analysis=result.step_by_step_analysis,
        company=company,
        retrieved_pages=retrieved,
        dropped_pages=dropped,
        evidence=build_evidence(pages, cited),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("question")
    parser.add_argument("--kind", required=True, choices=sorted(ANSWER_PROMPTS))
    args = parser.parse_args()

    result = answer(args.question, args.kind)
    print(f"answer:     {result.value!r}")
    print(f"pages:      {[r['page'] for r in result.references]}")
    if result.dropped_pages:
        print(f"dropped:    {result.dropped_pages} (cited but not retrieved)")
    print(f"summary:    {result.reasoning_summary}")


if __name__ == "__main__":
    main()
