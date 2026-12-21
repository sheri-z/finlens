"""Score the system on the 17 questions with the organizers' rules, next to the winner's answers.

Scoring follows the organizers' rank.py (trustbit/enterprise-rag-challenge), which reports
answers (G) and references (R) separately:
    G: value score (0 to 1)
        number   within 1% of a gold value
        boolean  / name   case-insensitive equality
        names    Jaccard overlap of the name sets
        N/A only matches N/A
    R: reference score (0 to 1), starting from 1
        -0.1  for each cited page that is not a gold page
        -0.25 for each gold reference pool with no cited page
    total = G + R / 2, so at most 1.5 per question

Retrieval is also scored on its own, for questions with gold pages, from the 10 pages
handed to the answer model (computed from the gold pages, no LLM involved):
    Hit@1, Hit@10   a gold page is ranked first / among the 10 pages
    MRR             mean of 1 / rank of the first gold page (0 if none)
    pool recall     share of gold page groups with at least one page retrieved

Each wrong answer is attributed to retrieval (no gold page retrieved) or generation
(gold page retrieved, or no gold page exists, but the answer is still wrong).

Each run is saved to data/erc2/runs/<name>.json with the settings used, so different
configurations can be compared later.

Usage:
    # saved as runs/<timestamp>.json
    uv run python -m deep_financial.evaluation.evaluate
    uv run python -m deep_financial.evaluation.evaluate --name baseline
    # mean, min, max
    uv run python -m deep_financial.evaluation.evaluate --name baseline --repeat 3
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from deep_financial.config import get_settings
from deep_financial.core.telemetry import start_request
from deep_financial.model.domain import LLM_WEIGHT
from deep_financial.paths import DATA_DIR, RUNS_DIR
from deep_financial.service import retrieval
from deep_financial.service.answering import answer

WORKERS = 4


def compare(kind: str, gold: str, predicted) -> float:
    """Value score for one gold answer, same rules as the organizers' compare()."""
    if predicted == "N/A" and gold == "N/A":
        return 1.0
    if gold == "N/A" or predicted == "N/A":
        return 0.0
    if kind == "number":
        try:
            gold_f, predicted_f = float(gold), float(predicted)
        except (TypeError, ValueError):
            return 0.0
        return 1.0 if abs(predicted_f - gold_f) < 0.01 * gold_f else 0.0
    if kind in ("boolean", "name"):
        return 1.0 if str(gold).strip().lower() == str(predicted).strip().lower() else 0.0
    if kind == "names":
        if isinstance(predicted, str):
            predicted = [p.strip() for p in predicted.split(",")]
        gold_names = set(str(gold).strip().lower().split(","))
        predicted_names = {str(p).strip().lower() for p in predicted}
        return len(gold_names & predicted_names) / len(gold_names | predicted_names)
    raise ValueError(f"unknown kind {kind}")


def reference_score(cited: list[str], gold_pools: list[list[str]]) -> float:
    """References are "<sha1>:<page>" strings."""
    if not gold_pools and not cited:
        return 1.0
    gold = {ref for pool in gold_pools for ref in pool}
    score = 1.0
    score -= 0.1 * sum(1 for ref in cited if ref not in gold)
    score -= 0.25 * sum(1 for pool in gold_pools if not set(cited) & set(pool))
    return max(0.0, score)


def score_answer(question: dict, value, cited: list[str]) -> dict:
    gold_pools = [
        [f"{r['sha1']}:{r['page']}" for r in pool] for pool in question["gold_reference_pools"]
    ]
    value_score = max(compare(question["kind"], g, value) for g in question["gold_answers"])
    ref_score = reference_score(cited, gold_pools)
    return {"value": value_score, "reference": ref_score, "total": value_score + ref_score / 2}


def retrieval_score(question: dict, retrieved_pages: list[int]) -> dict | None:
    """Ranking metrics for the retrieved pages, or None if the question has no gold pages."""
    pools = [{r["page"] for r in pool} for pool in question["gold_reference_pools"]]
    if not pools:
        return None
    gold = set().union(*pools)
    rank = next((i for i, p in enumerate(retrieved_pages, 1) if p in gold), None)
    return {
        "first_gold_rank": rank,
        "hit@1": float(rank == 1),
        "hit@10": float(rank is not None and rank <= 10),
        "mrr": 1 / rank if rank else 0.0,
        "pool_recall": sum(bool(pool & set(retrieved_pages)) for pool in pools) / len(pools),
    }


def error_source(score: dict, retrieval: dict | None) -> str | None:
    if score["value"] == 1.0:
        return None
    if retrieval is not None and retrieval["hit@10"] == 0.0:
        return "retrieval"
    return "generation"


def ilya_scores(questions: list[dict]) -> list[dict]:
    answers = {
        a["question_text"]: a for a in json.loads((DATA_DIR / "answers_ilya.json").read_text())
    }
    results = []
    for q in questions:
        a = answers[q["text"]]
        cited = [f"{r['pdf_sha1']}:{r['page_index'] + 1}" for r in a["references"]]  # 0-based
        results.append(
            {"value": a["value"], "cited": cited, "score": score_answer(q, a["value"], cited)}
        )
    return results


def answer_tracked(question: dict):
    """Answer one question and return it with its token usage and latency."""
    tracker = start_request()
    start = time.perf_counter()
    result = answer(question["text"], question["kind"])
    usage = tracker.summary()
    usage["latency_seconds"]["total"] = round(time.perf_counter() - start, 3)
    return result, usage


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100)."""
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def usage_totals(results: list[dict]) -> dict | None:
    """Per-request latency and token statistics. Latency is measured with WORKERS requests
    running at the same time, so it is higher than for a single request."""
    usages = [r["usage"] for r in results if r.get("usage")]
    if not usages:
        return None
    latency = [u["latency_seconds"]["total"] for u in usages]
    tokens = [u["total_tokens"] for u in usages]
    costs = [u["cost_usd"] for u in usages]
    return {
        "requests": len(usages),
        "latency_seconds": {
            "mean": round(sum(latency) / len(latency), 2),
            "p50": round(percentile(latency, 50), 2),
            "p95": round(percentile(latency, 95), 2),
        },
        "total_tokens": {
            "mean": round(sum(tokens) / len(tokens)),
            "p50": round(percentile(tokens, 50)),
            "p95": round(percentile(tokens, 95)),
            "sum": sum(tokens),
        },
        "cost_usd": None if None in costs else round(sum(costs), 4),
    }


def run(questions: list[dict]) -> list[dict]:
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        tracked = list(pool.map(answer_tracked, questions))
    results = []
    for q, (a, usage) in zip(questions, tracked):
        cited = [f"{r['sha1']}:{r['page']}" for r in a.references]
        score = score_answer(q, a.value, cited)
        # A comparison question has gold pages in several reports; page numbers alone
        # cannot be ranked across reports, so it has no retrieval metrics.
        retrieval = None if q.get("companies") else retrieval_score(q, a.retrieved_pages)
        results.append(
            {
                **a.to_dict(),
                "cited": cited,
                "score": score,
                "retrieval": retrieval,
                "error": error_source(score, retrieval),
                "usage": usage,
            }
        )
    return results


def totals(results: list[dict]) -> dict:
    n = len(results)
    value = sum(r["score"]["value"] for r in results)
    reference = sum(r["score"]["reference"] for r in results)
    result = {
        "questions": n,
        "value": round(value, 2),
        "reference": round(reference, 2),
        "total": round(value + reference / 2, 2),
        "max_total": 1.5 * n,
    }
    scored = [r["retrieval"] for r in results if r.get("retrieval")]
    if scored:
        result["retrieval"] = {
            "questions": len(scored),
            **{
                k: round(sum(s[k] for s in scored) / len(scored), 3)
                for k in ("hit@1", "hit@10", "mrr", "pool_recall")
            },
        }
    if any("error" in r for r in results):
        errors = [r["error"] for r in results if r.get("error")]
        result["errors"] = {k: errors.count(k) for k in ("retrieval", "generation")}
    return result


def settings_snapshot() -> dict:
    s = get_settings()
    return {
        "llm_model": s.llm_model,
        "answer_model": s.answer_model,
        "embedding_model": s.embedding_model,
        "sample_chunks": retrieval.SAMPLE_CHUNKS,
        "top_pages": retrieval.TOP_PAGES,
        "rerank_batch": retrieval.RERANK_BATCH,
        "llm_weight": LLM_WEIGHT,
        "hybrid_search": s.hybrid_search,
    }


def short(value, width: int = 26) -> str:
    text = repr(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def print_report(questions: list[dict], ours: list[dict], ilya: list[dict]) -> None:
    print(
        f"{'kind':8} {'gold':26} {'ours':26} {'val':>4} {'ref':>4}   "
        f"{'ilya':26} {'val':>4} {'ref':>4}"
    )
    for q, o, i in zip(questions, ours, ilya):
        gold = q["gold_answers"][0] if len(q["gold_answers"]) == 1 else q["gold_answers"]
        print(
            f"{q['kind']:8} {short(gold):26} {short(o['value']):26} "
            f"{o['score']['value']:4.1f} {o['score']['reference']:4.2f}   "
            f"{short(i['value']):26} {i['score']['value']:4.1f} {i['score']['reference']:4.2f}"
        )
    print()
    for name, results in (("ours", ours), ("ilya", ilya)):
        t = totals(results)
        print(
            f"{name}: G answers {t['value']}/{t['questions']}  "
            f"R references {t['reference']}/{t['questions']}"
            f"  total {t['total']}/{t['max_total']}"
        )
    t = totals(ours)
    if "retrieval" in t:
        r = t["retrieval"]
        print(
            f"ours retrieval ({r['questions']} questions with gold pages): "
            f"Hit@1 {r['hit@1']:.2f}  Hit@10 {r['hit@10']:.2f}  MRR {r['mrr']:.2f}  "
            f"pool recall {r['pool_recall']:.2f}"
        )
    if "errors" in t:
        e = t["errors"]
        print(f"ours wrong answers: {e['retrieval']} retrieval, {e['generation']} generation")
    u = usage_totals(ours)
    if u:
        lat, tok = u["latency_seconds"], u["total_tokens"]
        print(
            f"ours per request: latency p50 {lat['p50']}s  p95 {lat['p95']}s  "
            f"tokens mean {tok['mean']}  p95 {tok['p95']}  cost ${u['cost_usd']}"
        )


def save_run(name: str, questions: list[dict], ours: list[dict], ilya: list[dict], elapsed: float):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "name": name,
        "settings": settings_snapshot(),
        "seconds": round(elapsed),
        "totals": totals(ours),
        "ilya_totals": totals(ilya),
        "usage_totals": usage_totals(ours),
        "answers": [
            {"question": q["text"], "kind": q["kind"], "gold": q["gold_answers"], **o}
            for q, o in zip(questions, ours)
        ],
    }
    path = RUNS_DIR / f"{name}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument(
        "--repeat", type=int, default=1, help="runs to average; answers vary between runs"
    )
    args = parser.parse_args()

    questions = json.loads((DATA_DIR / "questions.json").read_text())
    ilya = ilya_scores(questions)
    run_totals = []
    for i in range(1, args.repeat + 1):
        name = args.name if args.repeat == 1 else f"{args.name}-{i}"
        start = time.perf_counter()
        ours = run(questions)
        elapsed = time.perf_counter() - start
        print(f"\n=== {name} ===")
        print_report(questions, ours, ilya)
        path = save_run(name, questions, ours, ilya, elapsed)
        print(f"{elapsed:.0f}s  -> {path}")
        run_totals.append(totals(ours))

    if args.repeat > 1:
        print(f"\n=== {args.name}: {args.repeat} runs ===")
        rows = {k: [t[k] for t in run_totals] for k in ("value", "reference", "total")}
        if all("retrieval" in t for t in run_totals):
            for k in ("hit@1", "hit@10", "mrr"):
                rows[k] = [t["retrieval"][k] for t in run_totals]
        for key, values in rows.items():
            print(
                f"{key:9} mean {sum(values) / len(values):5.2f}  "
                f"min {min(values):5.2f}  max {max(values):5.2f}"
            )


if __name__ == "__main__":
    main()
