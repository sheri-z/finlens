"""Reranking batch size: retrieval quality, tokens and time on the questions with gold pages.

Each reranking request holds RERANK_BATCH pages. Larger batches repeat the long instruction fewer
times, so they should cost less and finish sooner. The question is whether the ranking gets worse.
Only retrieval runs (no answer step), on the questions that have gold pages.

Usage: RAG_DATA_DIR=data/erc2_full uv run python scripts/rerank_batch_experiment.py 2 4 6
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from deep_financial.core.telemetry import start_request
from deep_financial.evaluation.evaluate import retrieval_score
from deep_financial.paths import DATA_DIR
from deep_financial.service import retrieval

questions = [
    q
    for q in json.loads((DATA_DIR / "questions.json").read_text())
    if q["sha1"] and q["gold_reference_pools"]
]


def run_one(q):
    tracker = start_request()
    start = time.perf_counter()
    pages = retrieval.retrieve(q["text"])
    seconds = time.perf_counter() - start
    return retrieval_score(q, [p.page for p in pages]), tracker.summary(), seconds


for batch in [int(x) for x in sys.argv[1:]] or [2]:
    retrieval.RERANK_BATCH = batch
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, questions))
    n = len(results)
    scores = [r[0] for r in results]
    tokens = sum(r[1]["total_tokens"] for r in results) / n
    seconds = sum(r[2] for r in results) / n
    cost = sum(r[1]["cost_usd"] for r in results) / n
    hit1 = sum(s["hit@1"] for s in scores) / n
    hit10 = sum(s["hit@10"] for s in scores) / n
    mrr = sum(s["mrr"] for s in scores) / n
    print(
        f"batch {batch}: {n} questions  Hit@1 {hit1:.3f}  Hit@10 {hit10:.3f}  MRR {mrr:.3f}  "
        f"tokens {tokens:,.0f}  seconds {seconds:.1f}  cost ${cost:.4f}"
    )
