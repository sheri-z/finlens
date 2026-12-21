"""Questions that compare several companies, for example
'Which of the companies had the lowest total assets in EUR: "A", "B", "C"?'

As in the original approach, the question is split into one question per company, each is
answered from that company's own report (in parallel), and the answers are then compared.
Two differences from the original:
    - the split is a regular expression, not an LLM call. The benchmark uses one fixed
      sentence, so the match is exact, free and easy to debug
    - the comparison is done in Python on the numbers, not by an LLM. The sub-answers are
      already numbers (or N/A), so the largest or smallest is a lookup, not a judgment

A company is left out, as the question says, when its report is in another currency than the one
asked for (known from the tagging step, so no model call is made for it) or when its sub-answer
is N/A (data missing). Asking the model about a report in another currency was not reliable: Duni
Group (SEK) was sometimes answered with a number when EUR was asked. If no company is left,
the answer is N/A.

References are all pages cited for any of the companies, like the original.

Usage:
    uv run python -m deep_financial.service.comparison \\
        "Which of the companies had the lowest total assets in EUR \\
        at the end of the period listed in annual report: "A", "B"? ..."
"""

import argparse
import contextvars
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from deep_financial.core.log import log_event
from deep_financial.model.domain import Answer, Company, Comparison
from deep_financial.service.answering import answer
from deep_financial.service.routing import route

PATTERN = re.compile(
    r"which of the companies had the (?P<direction>lowest|highest) "
    r"(?P<metric>.+?) in (?P<currency>[A-Z]{3})\b",
    re.IGNORECASE,
)


def parse_comparison(question: str) -> Comparison | None:
    """The comparison a question asks for, or None if it is not of this form."""
    match = PATTERN.search(question)
    if not match:
        return None
    return Comparison(
        direction=match["direction"].lower(),
        metric=match["metric"].strip(),
        currency=match["currency"].upper(),
    )


def sub_question(comparison: Comparison, company: str) -> str:
    metric = comparison.metric[0].upper() + comparison.metric[1:]
    return (
        f"What was the {metric} (in {comparison.currency}) for {company} "
        "according to the annual report?"
    )


logger = logging.getLogger("deep_financial.comparison")


def in_currency(company: Company, comparison: Comparison) -> bool:
    """False if the report is known to be in another currency than the question asks for."""
    return not company.currency or company.currency.upper() == comparison.currency


def pick(comparison: Comparison, values: dict[str, float | int | str]) -> str | None:
    """The company with the lowest or highest number. Non-numbers (N/A) are ignored."""
    numbers = {
        name: value
        for name, value in values.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    if not numbers:
        return None
    choose = min if comparison.direction == "lowest" else max
    return choose(numbers, key=numbers.__getitem__)  # on a tie, the first company wins


def answer_comparison(question: str, companies: list[Company] | None = None) -> Answer:
    comparison = parse_comparison(question)
    if comparison is None:
        raise ValueError("not a comparison question")
    companies = companies or route(question)

    asked = [c for c in companies if in_currency(c, comparison)]
    skipped = [c for c in companies if c not in asked]

    # Pool threads start with an empty context; copy ours so token usage is still counted.
    jobs = [(c, sub_question(comparison, c.name), contextvars.copy_context()) for c in asked]
    answers = []
    if jobs:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            answers = list(pool.map(lambda j: j[2].run(answer, j[1], "number"), jobs))

    values = {c.name: a.value for (c, _, _), a in zip(jobs, answers)}
    values.update({c.name: "N/A" for c in skipped})
    winner = pick(comparison, values)

    references, seen = [], set()
    for a in answers:
        for ref in a.references:
            key = (ref["sha1"], ref["page"])
            if key not in seen:
                seen.add(key)
                references.append(ref)

    lines = []
    for c in companies:
        if c in skipped:
            lines.append(
                f"{c.name}: not asked, the report is in {c.currency}, "
                f"the question asks {comparison.currency}"
            )
        else:
            lines.append(f"{c.name}: {values[c.name]}")
    log_event(
        logger,
        logging.INFO,
        "compare.ok",
        direction=comparison.direction,
        metric=comparison.metric,
        currency=comparison.currency,
        winner=winner,
        values={name: value for name, value in values.items()},
        skipped_for_currency=[c.name for c in skipped],
    )
    if winner is None:
        summary = f"No company has a {comparison.metric} in {comparison.currency}."
    else:
        summary = f"{winner} has the {comparison.direction} {comparison.metric} ({values[winner]})."
    return Answer(
        question=question,
        kind="name",
        value=winner if winner is not None else "N/A",
        references=references if winner is not None else [],
        reasoning_summary=summary,
        step_by_step_analysis="Values per company (N/A is left out):\n" + "\n".join(lines),
        company=None,
        evidence=[
            {**item, "company": c.name}
            for (c, _, _), a in zip(jobs, answers)
            for item in a.evidence
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("question")
    args = parser.parse_args()
    result = answer_comparison(args.question)
    print(result.step_by_step_analysis)
    pages = [(r["sha1"][:8], r["page"]) for r in result.references]
    print(f"answer: {result.value!r}   pages: {pages}")


if __name__ == "__main__":
    main()
