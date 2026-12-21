"""Convert an evaluation run to the answers.json format of the course's evaluation.py.

evaluation.py expects {"answers": [{"question_text", "kind", "value", "references"}]}, where each
reference is {"pdf_sha1", "page_index"} and page_index starts at 0 (our pages start at 1).
Questions without an answer in the run (the multi-company ones) are left out; evaluation.py
counts them as wrong.

Usage:
    uv run python -m deep_financial.evaluation.export --run baseline
    uv run python -m deep_financial.evaluation.export --run baseline \
        --gt rag_evaluation/answers_groud_truth.json
"""

import argparse
import importlib.util
import json
from pathlib import Path

from deep_financial.paths import RUNS_DIR


def to_submission_answer(answer: dict) -> dict:
    return {
        "question_text": answer["question"],
        "kind": answer["kind"],
        "value": answer["value"],
        "references": [
            {"pdf_sha1": r["sha1"], "page_index": r["page"] - 1} for r in answer["references"]
        ],
        "reasoning_process": answer.get("reasoning_summary", ""),
    }


def export_run(run_path: Path, out_path: Path) -> int:
    run = json.loads(run_path.read_text())
    answers = [to_submission_answer(a) for a in run["answers"]]
    out_path.write_text(json.dumps({"answers": answers}, ensure_ascii=False, indent=2))
    return len(answers)


def score_with_evaluation_py(gt_path: Path, answers_path: Path) -> dict:
    """Run the course's evaluation.py (kept next to the ground truth) and count its verdicts."""
    spec = importlib.util.spec_from_file_location(
        "course_evaluation", gt_path.parent / "evaluation.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    log = module.evaluate_rag_performance(str(gt_path), str(answers_path))
    return {
        "answered": len(log),
        "fully_correct": sum("满分" in item["status"] for item in log),
        "value_match": sum(item["details"]["val_match"].startswith("匹配") for item in log),
        "page_match": sum(item["details"]["page_match"].startswith("匹配") for item in log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="run name in the runs directory")
    parser.add_argument("--gt", type=Path, help="ground truth file; also scores with evaluation.py")
    args = parser.parse_args()

    out_path = RUNS_DIR / f"{args.run}.answers.json"
    n = export_run(RUNS_DIR / f"{args.run}.json", out_path)
    print(f"{n} answers -> {out_path}")
    if args.gt:
        print(score_with_evaluation_py(args.gt, out_path))


if __name__ == "__main__":
    main()
