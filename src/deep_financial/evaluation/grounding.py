"""Check that an answer can be found on the pages it cites. No LLM, no cost.

The prompt asks the model to cite the pages that support its answer, and `answer.py` drops cited
pages that were never retrieved. That does not prove the cited page contains the answer. This check
does: a number must appear on a cited page, a name must appear in the text of a cited page.

    number   the significant digits of the answer match the digits of a number on the page, so
             59245000000 matches "59,245" (the unit scale is ignored, it is a separate problem)
    name     the name appears on the page, ignoring case
    names    every name appears on a cited page
    boolean  not checked: "True" or "False" has no text to find
    N/A      not checked: an N/A answer cites no page

An answer that fails is not necessarily wrong (the model may combine figures from two pages, or
the page may spell the name differently). It is a warning to look at.

Usage:
    uv run python -m deep_financial.evaluation.grounding --run full-100-final
"""

import argparse
import json
import re
from decimal import Decimal, InvalidOperation

from deep_financial.paths import CLEAN_DIR, RUNS_DIR

NUMBER = re.compile(r"\d[\d,]*\.?\d*")
MIN_DIGITS = 3  # shorter numbers match too many things to mean anything


def significant_digits(number: Decimal) -> str:
    return format(number.normalize(), "f").replace(".", "").replace("-", "").strip("0")


def page_numbers(text: str) -> set[str]:
    found = set()
    for token in NUMBER.findall(text):
        try:
            found.add(significant_digits(Decimal(token.replace(",", "").rstrip("."))))
        except InvalidOperation:
            continue
    return found


def is_grounded(kind: str, value, page_texts: list[str]) -> bool | None:
    """True or False, or None when the answer cannot be checked this way."""
    if value == "N/A" or not page_texts or kind == "boolean":
        return None
    joined = "\n".join(page_texts)
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        digits = significant_digits(Decimal(str(value)))
        if len(digits) < MIN_DIGITS:
            return None
        return digits in page_numbers(joined)
    names = value if isinstance(value, list) else [value]
    return all(str(n).lower() in joined.lower() for n in names if str(n).strip())


def cited_texts(references: list[dict]) -> list[str]:
    texts, cache = [], {}
    for ref in references:
        if ref["sha1"] not in cache:
            pages = json.loads((CLEAN_DIR / f"{ref['sha1']}.json").read_text())["pages"]
            cache[ref["sha1"]] = {p["page"]: p["text"] for p in pages}
        texts.append(cache[ref["sha1"]].get(ref["page"], ""))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="run name in the runs directory")
    args = parser.parse_args()
    run = json.loads((RUNS_DIR / f"{args.run}.json").read_text())

    rows = []
    for a in run["answers"]:
        grounded = is_grounded(a["kind"], a["value"], cited_texts(a["references"]))
        rows.append((a, grounded, a["score"]["value"] == 1.0))
    checked = [r for r in rows if r[1] is not None]
    print(f"run {args.run}: {len(checked)} of {len(rows)} answers can be checked")
    for label, want in (("grounded", True), ("not grounded", False)):
        group = [r for r in checked if r[1] is want]
        right = sum(1 for r in group if r[2])
        print(f"  {label:13} {len(group):3}   answer right: {right}/{len(group)}")
    for a, grounded, right in rows:
        if grounded is False:
            verdict = "right" if right else "WRONG"
            print(f"  NOT FOUND  {verdict}  {a['value']!r:.40}  {a['question'][:60]}")


if __name__ == "__main__":
    main()
