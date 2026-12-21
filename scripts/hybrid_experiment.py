"""Retrieval-only experiment: which candidate pool contains the gold pages? No LLM calls.

Usage: RAG_DATA_DIR=data/erc2_full uv run python scripts/hybrid_experiment.py
"""

import json

import numpy as np

from deep_financial.evaluation.evaluate import retrieval_score
from deep_financial.paths import DATA_DIR, METADATA_PATH
from deep_financial.service import retrieval
from deep_financial.service.bm25 import keyword_query, rrf
from deep_financial.service.embedding import embed
from deep_financial.service.routing import route

K = 30
questions = json.loads((DATA_DIR / "questions.json").read_text())
meta = {d["sha1"]: d for d in json.loads(METADATA_PATH.read_text())}


def clean_query(q: str, sha1: str) -> str:
    return keyword_query(q, tuple(meta[sha1]["routing_names"]))


def pages_of(sha1, chunk_ids, vec):
    chunks = retrieval._chunks(sha1)
    order, seen = [], set()
    for i in chunk_ids:
        p = chunks[i]["page"]
        if p not in seen:
            seen.add(p)
            order.append(p)
    return order


def variants(q, sha1, vec):
    index = retrieval._index(sha1)
    bm = retrieval._bm25(sha1)
    _, ids = index.search(vec.reshape(1, -1), K)
    v = [int(i) for i in ids[0] if i >= 0]
    raw = [i for i, _ in bm.top(q, K)]
    cq = clean_query(q, sha1)
    cln = [i for i, _ in bm.top(cq, K)]
    out = {"A vector": v}
    out["B rrf raw (current)"] = [i for i, _ in rrf([v, raw])][:K]
    out["C rrf cleaned query"] = [i for i, _ in rrf([v, cln])][:K]
    out["D union v30 + bm25-raw top5"] = v + [i for i in raw[:5] if i not in v]
    out["E union v30 + bm25-cleaned top5"] = v + [i for i in cln[:5] if i not in v]
    out["F union v30 + bm25-cleaned top10"] = v + [i for i in cln[:10] if i not in v]
    out["G bm25 cleaned only"] = cln
    return out


rows = {}
vecs = embed([q["text"] for q in questions])
for q, vec in zip(questions, vecs):
    sha1 = route(q["text"])[0].sha1
    for name, chunk_ids in variants(q["text"], sha1, np.array(vec, dtype="float32")).items():
        pages = pages_of(sha1, chunk_ids, vec)
        r = retrieval_score(q, pages)
        if r:
            rows.setdefault(name, []).append((r["pool_recall"], r["hit@10"], r["mrr"], len(pages)))
print(f"{'variant':36} {'n':>3} {'pool recall':>11} {'Hit@10':>7} {'MRR':>6} {'pages':>6}")
for name, rs in rows.items():
    n = len(rs)
    print(
        f"{name:36} {n:>3} {sum(r[0] for r in rs) / n:11.3f} {sum(r[1] for r in rs) / n:7.3f} "
        f"{sum(r[2] for r in rs) / n:6.3f} {sum(r[3] for r in rs) / n:6.1f}"
    )
print()
for q in questions[:3]:
    sha1 = route(q["text"])[0].sha1
    print(clean_query(q["text"], sha1), "<-", q["text"][:70])
