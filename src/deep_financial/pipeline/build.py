"""Build the knowledge base: download, parse, clean, tag, ingest, with timing for each stage.

Each stage runs as its own process (`python -m deep_financial.pipeline.<stage>`). That keeps
torch (parse) out of the processes that search or write vectors, where its OpenMP runtime
crashed FAISS on macOS (FAISS is gone, the separation stays: parsing is the heavy stage).

Output next to the data, in the data directory (see deep_financial.paths):
    build.log          everything the stages printed, to follow a long run with `tail -f`
    build_report.json  seconds per stage, pages, chunks, embedding tokens, cost estimate

A stage that fails stops the build, with the report written so far. Stages are resumable
(parse skips reports it already did), so running the same command again continues. The report
keeps the latest result of every stage, so it stays complete when the build runs in pieces;
the seconds of a resumed parse count only the last run.

Usage:
    # the 5-report knowledge base
    uv run python -m deep_financial.pipeline.build
    RAG_DATA_DIR=data/erc2_full uv run python -m deep_financial.pipeline.build --all \
        --pdf-source pdfs
    uv run python -m deep_financial.pipeline.build --stages tag ingest      # only some stages
"""

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime

from deep_financial.paths import CLEAN_DIR, DATA_DIR, INDEX_DIR, PAGES_DIR, PDF_DIR

STAGES = ["download", "parse", "clean", "tag", "ingest"]
LOG_PATH = DATA_DIR / "build.log"
REPORT_PATH = DATA_DIR / "build_report.json"


def count_pages(directory) -> int:
    total = 0
    for path in directory.glob("*.json"):
        total += json.loads(path.read_text())["page_count"]
    return total


def stage_stats(stage: str, output: str) -> dict:
    """Numbers that describe what a stage produced."""
    if stage == "download":
        return {"reports": len(list(PDF_DIR.glob("*.pdf")))}
    if stage == "parse":
        return {"reports": len(list(PAGES_DIR.glob("*.json"))), "pages": count_pages(PAGES_DIR)}
    if stage == "clean":
        return {"reports": len(list(CLEAN_DIR.glob("*.json"))), "pages": count_pages(CLEAN_DIR)}
    if stage == "ingest":
        chunks = sum(len(json.loads(p.read_text())) for p in INDEX_DIR.glob("*.chunks.json"))
        tokens = re.search(r"embedded ([\d,]+) tokens, about \$([\d.]+)", output)
        return {
            "chunks": chunks,
            "embedding_tokens": int(tokens.group(1).replace(",", "")) if tokens else None,
            "embedding_cost_usd": float(tokens.group(2)) if tokens else None,
        }
    return {}


def run_stage(stage: str, extra_args: list[str]) -> dict:
    command = [sys.executable, "-m", f"deep_financial.pipeline.{stage}", *extra_args]
    start = time.perf_counter()
    with open(LOG_PATH, "a") as log:
        log.write(f"\n===== {stage}: {' '.join(command[2:])} =====\n")
        log.flush()
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        output = []
        for line in process.stdout:
            log.write(line)
            log.flush()
            output.append(line)
        returncode = process.wait()
    seconds = round(time.perf_counter() - start, 1)
    return {
        "stage": stage,
        "seconds": seconds,
        "returncode": returncode,
        **stage_stats(stage, "".join(output)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--all", action="store_true", help="all 100 reports (download stage)")
    parser.add_argument("--pdf-source", help="folder with PDFs to copy (download stage)")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_args = (["--all"] if args.all else []) + (
        ["--pdf-source", args.pdf_source] if args.pdf_source else []
    )
    previous = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    results = {r["stage"]: r for r in previous.get("stages", [])}
    report = {
        "data_dir": str(DATA_DIR),
        "started_at": previous.get("started_at", datetime.now().isoformat(timespec="seconds")),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"building in {DATA_DIR}; follow the output with: tail -f {LOG_PATH}", flush=True)

    for stage in args.stages:
        print(f"-> {stage} ...", flush=True)
        result = run_stage(stage, download_args if stage == "download" else [])
        results[stage] = result
        report["stages"] = [results[name] for name in STAGES if name in results]
        report["total_seconds"] = round(sum(r["seconds"] for r in report["stages"]), 1)
        report["updated_at"] = datetime.now().isoformat(timespec="seconds")
        REPORT_PATH.write_text(json.dumps(report, indent=2))  # after every stage, even a failed one
        detail = {k: v for k, v in result.items() if k not in ("stage", "seconds", "returncode")}
        print(f"   {stage}: {result['seconds']}s {detail}", flush=True)
        if result["returncode"] != 0:
            raise SystemExit(
                f"stage '{stage}' failed (exit code {result['returncode']}); see {LOG_PATH}"
            )
    print(f"done in {report['total_seconds']}s -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
