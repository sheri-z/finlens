"""Follow one request back from the log to the text of the report.

Every request has a `request_id`, and its `ask.ok` line lists the evidence: the pages the answer
was based on and the ids of the chunks that found them. A chunk id is the position of the chunk in
`indexes/<sha1>.chunks.json`, so this command prints the lines of the request and the text of the
chunks behind the answer.

Usage:
    uv run python -m deep_financial.evaluation.trace REQUEST_ID
    uv run python -m deep_financial.evaluation.trace REQUEST_ID --log logs/requests.jsonl --all
"""

import argparse
import json
from pathlib import Path

from deep_financial.config import get_settings
from deep_financial.paths import INDEX_DIR, PROJECT_ROOT


def read_request(log_path: Path, request_id: str) -> list[dict]:
    """The log lines of one request, in the order they were written."""
    lines = []
    for text in log_path.read_text().splitlines():
        try:
            line = json.loads(text)
        except json.JSONDecodeError:
            continue  # a stray non-JSON line, for example from a library
        if line.get("request_id") == request_id:
            lines.append(line)
    return lines


def chunk_text(sha1: str, chunk_id: int) -> str:
    chunks = json.loads((INDEX_DIR / f"{sha1}.chunks.json").read_text())
    return chunks[chunk_id]["text"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("request_id")
    parser.add_argument("--log", type=Path, help="log file (default: LOG_FILE from the settings)")
    parser.add_argument("--all", action="store_true", help="also print pages that were not cited")
    args = parser.parse_args()

    configured = get_settings().log_file
    log_file = args.log or (PROJECT_ROOT / configured if configured else None)
    if log_file is None or not log_file.exists():
        raise SystemExit("no log file: pass --log or set LOG_FILE")
    lines = read_request(log_file, args.request_id)
    if not lines:
        raise SystemExit(f"no lines for request {args.request_id} in {log_file}")

    for line in lines:
        extra = {
            k: v
            for k, v in line.items()
            if k
            not in {
                "time",
                "level",
                "logger",
                "event",
                "request_id",
                "evidence",
                "pages",
                "exception",
            }
        }
        shown = json.dumps(extra, ensure_ascii=False)[:160]
        print(f"{line['time'][11:23]}  {line['level']:8} {line['event']:22} {shown}")

    final = next((line for line in lines if line["event"] == "ask.ok"), None)
    if final is None:
        return
    print("\nEvidence (page, chunk ids, vector score, LLM score):")
    for item in final.get("evidence", []):
        if not item["cited"] and not args.all:
            continue
        mark = "cited" if item["cited"] else "     "
        scores = f"vector {item['vector']}  llm {item['llm']}"
        print(f"  {mark} page {item['page']:>4}  chunks {item['chunk_ids']}  {scores}")
        for chunk_id in item["chunk_ids"]:
            text = chunk_text(item["sha1"], chunk_id).replace("\n", " ")
            print(f"        [{chunk_id}] {text[:200]}")


if __name__ == "__main__":
    main()
