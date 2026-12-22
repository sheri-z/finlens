"""Add, replace or remove one report without rebuilding the knowledge base.

A report is identified by the SHA1 of its PDF. The pipeline stages skip every report whose
outputs are newer than its inputs, so after one report changes only that report is parsed,
cleaned, tagged (one LLM call) and embedded. For a 150-page report this takes a few minutes
and costs a few cents, instead of about an hour for the 100-report knowledge base.

Usage:
    uv run python -m finlens.pipeline.update add report.pdf --name "Acme Corp." \
        --currency USD \\
        --industry Technology
    uv run python -m finlens.pipeline.update add new.pdf --name "Acme Corp." \
        --currency USD \\
        --industry Technology --replaces 0279901b          # a newer report of the same company
    uv run python -m finlens.pipeline.update remove 0279901b

A running API keeps the old knowledge base in memory. Call POST /reload (or restart it) after
the update. Use RAG_DATA_DIR to pick the knowledge base, as for the other commands.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

from finlens.paths import (
    CLEAN_DIR,
    DATA_DIR,
    INDEX_DIR,
    METADATA_PATH,
    PAGES_DIR,
    PARSED_DIR,
    PDF_DIR,
)
from finlens.pipeline.build import run_stage
from finlens.service import vector_store

SUBSET_PATH = DATA_DIR / "subset.csv"
REQUIRED_COLUMNS = ["sha1", "cur", "company_name", "major_industry"]


def file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_subset() -> tuple[list[str], list[dict]]:
    if not SUBSET_PATH.exists():
        return REQUIRED_COLUMNS, []
    with open(SUBSET_PATH, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def write_subset(fields: list[str], rows: list[dict]) -> None:
    with open(SUBSET_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


class ReportNotFound(Exception):
    """No report, or more than one, starts with the given sha1 prefix."""


def find_sha1(prefix: str) -> str:
    matches = [r["sha1"] for r in read_subset()[1] if r["sha1"].startswith(prefix)]
    if len(matches) != 1:
        raise ReportNotFound(f"'{prefix}' matches {len(matches)} reports in {SUBSET_PATH}")
    return matches[0]


def register(pdf: Path, name: str, currency: str, industry: str) -> str:
    """Copy the PDF into the knowledge base folder and list it in subset.csv."""
    sha1 = file_sha1(pdf)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, PDF_DIR / f"{sha1}.pdf")
    fields, rows = read_subset()
    row = {"sha1": sha1, "cur": currency, "company_name": name, "major_industry": industry}
    rows = [r for r in rows if r["sha1"] != sha1] + [row]
    write_subset(fields, rows)
    return sha1


def unregister(sha1: str) -> list[str]:
    """Delete every file of a report and its row in subset.csv. Returns the deleted paths."""
    deleted = []
    candidates = [
        PDF_DIR / f"{sha1}.pdf",
        PARSED_DIR / f"{sha1}.docling.json",
        PAGES_DIR / f"{sha1}.json",
        CLEAN_DIR / f"{sha1}.json",
        INDEX_DIR / f"{sha1}.chunks.json",
    ]
    for path in candidates:
        if path.exists():
            path.unlink()
            deleted.append(path.name)
    if vector_store.has_report(sha1):
        vector_store.drop_report(sha1)
        deleted.append(f"{sha1}: vectors in the vector database")
    fields, rows = read_subset()
    write_subset(fields, [r for r in rows if r["sha1"] != sha1])
    if METADATA_PATH.exists():  # the routing list, so questions stop going to the removed report
        docs = json.loads(METADATA_PATH.read_text())
        kept = [d for d in docs if d["sha1"] != sha1]
        if len(kept) != len(docs):
            METADATA_PATH.write_text(json.dumps(kept, indent=2, ensure_ascii=False))
            deleted.append(f"{sha1}: entry in metadata.json")
    return deleted


REFRESH_STAGES = ["parse", "clean", "tag", "ingest"]


class UpdateFailed(Exception):
    """A stage of the update exited with an error."""


def _run_in_process(function: Callable[[], object]) -> dict:
    start = time.perf_counter()
    function()
    return {"stage": "ingest", "seconds": round(time.perf_counter() - start, 1), "returncode": 0}


def refresh(
    on_stage: Callable[[str, dict], None] | None = None,
    ingest: Callable[[], object] | None = None,
) -> list[dict]:
    """Run the stages that depend on the report files. Unchanged reports are skipped.

    `on_stage(stage, result)` is called after each stage, so a caller can show progress.
    `ingest` replaces the ingest subprocess: a running API holds the Milvus Lite file, which no
    second process can open, so it runs the ingest itself.
    """
    results = []
    for stage in REFRESH_STAGES:
        result = _run_in_process(ingest) if stage == "ingest" and ingest else run_stage(stage, [])
        results.append(result)
        if on_stage:
            on_stage(stage, result)
        if result["returncode"] != 0:
            raise UpdateFailed(f"stage '{stage}' failed; see build.log in {DATA_DIR}")
    return results


def show_progress(stage: str, result: dict) -> None:
    print(f"-> {stage}: {result['seconds']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="add a report, or replace one with --replaces")
    add.add_argument("pdf", type=Path)
    add.add_argument("--name", required=True, help="company name, as questions will spell it")
    add.add_argument("--currency", required=True)
    add.add_argument("--industry", required=True)
    add.add_argument("--replaces", help="sha1 prefix of the report this one replaces")
    remove = commands.add_parser("remove", help="remove a report")
    remove.add_argument("sha1", help="sha1 prefix")
    for command in (add, remove):
        command.add_argument(
            "--no-refresh",
            action="store_true",
            help="only register the change; a running API processes it on POST /reload?parse=true",
        )
    args = parser.parse_args()
    try:
        run_command(args)
    except ReportNotFound as exc:
        raise SystemExit(str(exc)) from None


def run_command(args: argparse.Namespace) -> None:
    if args.command == "add":
        if not args.pdf.exists():
            sys.exit(f"{args.pdf} not found")
        old = find_sha1(args.replaces) if args.replaces else None
        sha1 = register(args.pdf, args.name, args.currency, args.industry)
        if old and old != sha1:
            print(f"removed the old report {old[:8]}: {', '.join(unregister(old))}")
        print(f"added {sha1[:8]} ({args.name})")
    else:
        sha1 = find_sha1(args.sha1)
        print(f"removed {sha1[:8]}: {', '.join(unregister(sha1))}")
    if args.no_refresh:
        print("registered. Run POST /reload?parse=true on a running API,")
        print("or run this command again without --no-refresh.")
        return
    try:
        refresh(on_stage=show_progress)
    except UpdateFailed as exc:
        raise SystemExit(str(exc)) from None
    print("done. Call POST /reload on a running API, or restart it.")


if __name__ == "__main__":
    main()
