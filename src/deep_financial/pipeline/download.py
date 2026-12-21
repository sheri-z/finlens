"""Download annual reports from the Enterprise RAG Challenge round 2 with gold answers.

Two sizes:
    default   5 reports with the most single-company questions (17 questions, 6 gold N/A)
    --all     all 100 competition reports (92 single-company questions; the 8 comparison
              questions that name several companies are skipped)

Sources, each pinned to a fixed commit so the data never changes under us:
    trustbit/enterprise-rag-challenge   PDFs and manually proofread gold answers (organizers)
    IlyaRice/RAG-Challenge-2            company metadata (subset.csv) and the winner's answers

Output in the data directory (data/erc2 by default, see deep_financial.paths):
    pdf_reports/<sha1>.pdf     the reports, verified against the SHA-1 in the file name
    subset.csv                 organizer metadata and tags for these companies
    questions.json             questions with gold answers and gold page references
    answers_ilya.json          the winning system's answers to the same questions

Usage:
    uv run python -m deep_financial.pipeline.download
    RAG_DATA_DIR=data/erc2_full uv run python -m deep_financial.pipeline.download --all \
        --pdf-source pdfs
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from deep_financial.paths import DATA_DIR, PDF_DIR

ORGANIZER_URL = (
    "https://raw.githubusercontent.com/trustbit/enterprise-rag-challenge/"
    "a4abdb9478c7c1021a916006d56605cc94bd4dde/round2"
)
ILYA_URL = (
    "https://raw.githubusercontent.com/IlyaRice/RAG-Challenge-2/"
    "452d688d1e0d6c3dc5150f9e42c2facb477178b7/data/erc2_set"
)


COMPANIES = {
    "aa781901e117281bfee6f8e4bea6fc9c9bada62e": "AA Limited",
    "a69ebee82a9acd54117407ca3697db0d7bfbfdac": "HCA Healthcare, Inc.",
    "b947c33b370d8a3251ef9c36ce7d71e8d16f4f8e": "Wheeler Real Estate Investment Trust, Inc.",
    "78c71282723c2d66216cbba13183d19349d302b8": "Ritchie Bros. Auctioneers Incorporated",
    "da663e46fbf02ec8a90b3f3c1079ef4c9f7907e1": "Albany International Corp.",
}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as resp:
        return resp.read()


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def load_all_companies() -> dict[str, str]:
    """sha1 -> company name for all 100 competition reports."""
    text = fetch(f"{ILYA_URL}/subset.csv").decode()
    return {r["sha1"]: r["company_name"] for r in csv.DictReader(io.StringIO(text))}


def companies_in(question: str, companies: dict[str, str]) -> list[str]:
    """sha1 of every company a question names.

    Longest names first, and each match is cut out of the question, so a short name inside
    a longer one is not counted twice. Whole words only, ignoring case.
    """
    found = []
    for digest, name in sorted(companies.items(), key=lambda item: len(item[1]), reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        if pattern.search(question):
            found.append(digest)
            question = pattern.sub(" ", question)
    return found


def company_of(question: str, companies: dict[str, str]) -> str | None:
    """sha1 of the one company a question names, or None if it names none or several."""
    found = companies_in(question, companies)
    return found[0] if len(found) == 1 else None


def parse_reference(ref: str) -> dict:
    """Gold references look like "<sha1>:<page_index>" with 0-based page indexes.

    Converted to 1-based page numbers to match the rest of the pipeline. Checked by hand:
    e.g. Albany's R&D spending (31.4) appears on page 16, gold reference index 15.
    """
    sha, page_index = ref.split(":")
    return {"sha1": sha, "page": int(page_index) + 1}


def download_pdfs(companies: dict[str, str], pdf_source: Path | None) -> None:
    """Put every report in PDF_DIR: copy it from pdf_source if it is there, else download it."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for digest, name in companies.items():
        dest = PDF_DIR / f"{digest}.pdf"
        if dest.exists() and sha1(dest.read_bytes()) == digest:
            print(f"skip  {dest.name}  {name}")
            continue
        local = pdf_source / dest.name if pdf_source else None
        if local and local.exists():
            data, how = local.read_bytes(), "copied"
        else:
            data, how = fetch(f"{ORGANIZER_URL}/pdfs/{dest.name}"), "downloaded"
        if sha1(data) != digest:
            sys.exit(f"checksum mismatch for {dest.name} ({how})")
        dest.write_bytes(data)
        print(f"ok    {dest.name}  {name} ({len(data) / 1e6:.1f} MB, {how})")


def write_subset(companies: dict[str, str]) -> None:
    rows = list(csv.DictReader(io.StringIO(fetch(f"{ILYA_URL}/subset.csv").decode())))
    rows = [r for r in rows if r["sha1"] in companies]
    with open(DATA_DIR / "subset.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"ok    subset.csv ({len(rows)} companies)")


def write_questions(companies: dict[str, str], include_comparisons: bool) -> list[dict]:
    gold = json.loads(fetch(f"{ORGANIZER_URL}/answers.json"))
    questions, skipped = [], 0
    for text, info in gold.items():
        found = companies_in(text, companies)
        # Questions that compare several companies are only kept when all reports are present.
        if len(found) != 1 and not (include_comparisons and len(found) > 1):
            skipped += 1
            continue
        sha = found[0] if len(found) == 1 else None
        questions.append(
            {
                "text": text,
                "kind": info["kind"],
                "sha1": sha,
                "company": companies[sha] if sha else None,
                **({"companies": found} if sha is None else {}),
                # several answers / reference pools mean any one of them is accepted
                "gold_answers": info["answers"],
                "gold_reference_pools": [
                    [parse_reference(r) for r in pool] for pool in info["reference_pools"]
                ],
            }
        )
    (DATA_DIR / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False))
    print(f"ok    questions.json ({len(questions)} questions, {skipped} skipped)")
    return questions


def write_ilya_answers(questions: list[dict]) -> None:
    ours = {q["text"] for q in questions}
    answers = json.loads(fetch(f"{ILYA_URL}/answers_1st_place_o3-mini.json"))["answers"]
    answers = [a for a in answers if a["question_text"] in ours]
    (DATA_DIR / "answers_ilya.json").write_text(json.dumps(answers, indent=2, ensure_ascii=False))
    print(f"ok    answers_ilya.json ({len(answers)} answers)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--all", action="store_true", help="all 100 reports instead of the 5")
    parser.add_argument(
        "--pdf-source",
        type=Path,
        help="folder with <sha1>.pdf files to copy (verified) instead of downloading",
    )
    args = parser.parse_args()

    if args.all and not os.environ.get("RAG_DATA_DIR"):
        sys.exit("--all needs its own data directory, e.g. RAG_DATA_DIR=data/erc2_full")
    companies = load_all_companies() if args.all else COMPANIES

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_pdfs(companies, args.pdf_source)
    write_subset(companies)
    questions = write_questions(companies, include_comparisons=args.all)
    write_ilya_answers(questions)
    print(f"done -> {DATA_DIR}")


if __name__ == "__main__":
    main()
