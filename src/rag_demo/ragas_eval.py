"""Check answers for unsupported claims with RAGAS Faithfulness.

The organizers' scores (evaluate.py) say whether an answer matches the gold answer. They cannot
say whether the explanation behind it is backed by the report. RAGAS Faithfulness does that:
an evaluator LLM splits the response into claims and checks each claim against the retrieved
pages. Score = supported claims / all claims, from 0 to 1.

Why only this RAGAS metric: our questions have gold answers and gold pages, so answer
correctness and retrieval are scored exactly by evaluate.py without an LLM judge. Faithfulness
is the one thing rules cannot check.

Input is a run saved by evaluate.py, so the pipeline is not run again:
    response            reasoning summary + final answer
    retrieved_contexts  the pages given to the answer model, each labeled with company and page
N/A answers are skipped: they make no claim about the report to check.

Usage:
    uv run python -m rag_demo.ragas_eval                     # latest run in data/erc2/runs/
    uv run python -m rag_demo.ragas_eval --run gpt-4o-mini-1
"""

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # RAGAS sends usage analytics by default

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402

from openai import AsyncOpenAI  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import Faithfulness  # noqa: E402

from rag_demo.config import get_settings  # noqa: E402
from rag_demo.paths import CLEAN_DIR, RUNS_DIR  # noqa: E402

CONCURRENCY = 4


def load_pages(sha1: str) -> dict[int, str]:
    pages = json.loads((CLEAN_DIR / f"{sha1}.json").read_text())["pages"]
    return {p["page"]: p["text"] for p in pages}


def sample(answer: dict, sha1: str) -> dict | None:
    """RAGAS inputs for one answer, or None if there is nothing to check."""
    if answer["value"] == "N/A" or not answer["retrieved_pages"]:
        return None
    pages = load_pages(sha1)
    company = answer["company"]
    return {
        "user_input": answer["question"],
        "response": f"{answer['reasoning_summary']}\nFinal answer: {answer['value']}",
        # The page text says "we", not the company name; label each page so claims such as
        # "HCA operated 182 hospitals" can be checked.
        "retrieved_contexts": [
            f"{company} annual report, page {n}:\n{pages[n]}" for n in answer["retrieved_pages"]
        ],
    }


async def score_all(samples: list[dict]) -> list[float | None]:
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
    metric = Faithfulness(llm=llm_factory(settings.llm_model, client=client))
    limit = asyncio.Semaphore(CONCURRENCY)

    async def one(s: dict) -> float | None:
        async with limit:
            try:
                return (await metric.ascore(**s)).value
            except Exception as exc:  # one failed judgment should not stop the run
                print(f"  failed: {s['user_input'][:60]}... ({type(exc).__name__})")
                return None

    return await asyncio.gather(*(one(s) for s in samples))


def latest_run() -> str:
    runs = sorted(
        (
            p
            for p in RUNS_DIR.glob("*.json")
            if not p.name.endswith((".ragas.json", ".answers.json"))
        ),
        key=lambda p: p.stat().st_mtime,
    )
    if not runs:
        raise SystemExit(f"no runs in {RUNS_DIR}; run rag_demo.evaluate first")
    return runs[-1].stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", help="run name in data/erc2/runs/ (default: latest)")
    args = parser.parse_args()

    name = args.run or latest_run()
    run = json.loads((RUNS_DIR / f"{name}.json").read_text())
    questions = json.loads((RUNS_DIR.parent / "questions.json").read_text())
    sha1_of = {q["text"]: q["sha1"] for q in questions}

    # A comparison question draws on several reports, so it has no single context to judge.
    single = [a for a in run["answers"] if sha1_of[a["question"]] is not None]
    pairs = [(a, sample(a, sha1_of[a["question"]])) for a in single]
    to_score = [(a, s) for a, s in pairs if s is not None]
    print(f"run {name}: scoring {len(to_score)} answers, skipping {len(pairs) - len(to_score)} N/A")
    scores = asyncio.run(score_all([s for _, s in to_score]))

    rows = []
    for (a, _), score in zip(to_score, scores):
        correct = a["score"]["value"] == 1.0
        rows.append({"question": a["question"], "value": a["value"], "correct": correct,
                     "faithfulness": score})  # fmt: skip
        shown = "  -  " if score is None else f"{score:.2f}"
        print(
            f"{shown}  {'right' if correct else 'WRONG'}  "
            f"{a['value']!r:24.24}  {a['question'][:56]}"
        )

    valid = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    mean = sum(valid) / len(valid) if valid else None
    summary = {
        "run": name,
        "evaluator_model": get_settings().llm_model,
        "scored": len(valid),
        "skipped_na": len(pairs) - len(to_score),
        "faithfulness_mean": round(mean, 3) if mean is not None else None,
        "fully_supported": sum(1 for v in valid if v == 1.0),
        "answers": rows,
    }
    out = RUNS_DIR / f"{name}.ragas.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if mean is not None:
        print(
            f"faithfulness mean {mean:.2f}, "
            f"fully supported {summary['fully_supported']}/{len(valid)}"
        )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
