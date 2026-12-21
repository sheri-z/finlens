"""How often does the number answer forget to apply "in millions"?

Asks "Total assets" for companies whose reports state amounts in millions, several times each. The
final number is compared with the amount that the model's own summary quotes with its unit
("EUR 59,245 million"). No gold answers are needed: a mismatch means the unit was not applied.

Usage: RAG_DATA_DIR=data/erc2_full uv run python scripts/unit_experiment.py [repeats]
"""

import re
import sys
from concurrent.futures import ThreadPoolExecutor

from deep_financial.service.answering import answer

COMPANIES = [
    ("Microsoft Corporation", "USD"),
    ("Alcoa Corporation", "USD"),
    ("Toshiba Corporation", "JPY"),
    ("RWE AG", "EUR"),
    ("Poste Italiane", "EUR"),
    ("Jefferies Financial Group Inc.", "USD"),
    ("AstraZeneca", "USD"),
    ("Commerzbank", "EUR"),
    ("Emera Inc.", "CAD"),
    ("Empire Company Limited", "CAD"),
    ("Suncorp Group", "AUD"),
    ("Aptiv PLC", "USD"),
]
repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
jobs = [(c, cur) for c, cur in COMPANIES for _ in range(repeats)]


def run(job):
    company, currency = job
    question = (
        f"What was the Total assets (in {currency}) for {company} according to the annual report?"
    )
    return company, answer(question, "number")


with ThreadPoolExecutor(max_workers=6) as pool:
    results = list(pool.map(run, jobs))

UNITS = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
STATED = re.compile(r"([\d][\d,]*\.?\d*)\s*(thousand|million|billion)", re.I)


def stated_value(summary: str) -> float | None:
    """The first amount with a unit that the model's own summary mentions, as a full number."""
    match = STATED.search(summary)
    if not match:
        return None
    return float(match[1].replace(",", "")) * UNITS[match[2].lower()]


rows_by_company = {}
for company, a in results:
    expected = stated_value(a.reasoning_summary)
    numeric = isinstance(a.value, (int, float)) and not isinstance(a.value, bool)
    if expected is None or not numeric:
        verdict = "unchecked"
    elif abs(a.value - expected) <= 0.01 * expected:
        verdict = "ok"
    else:
        verdict = "WRONG"
    rows_by_company.setdefault(company, []).append((verdict, a.value))
counts = {"ok": 0, "WRONG": 0, "unchecked": 0}
for company, rows in rows_by_company.items():
    for verdict, _ in rows:
        counts[verdict] += 1
    print(f"{company:34} {[v for v, _ in rows]}   values {[x for _, x in rows]}")
print(f"\n{counts}  (WRONG: the final number differs from the amount in the model's own summary)")
