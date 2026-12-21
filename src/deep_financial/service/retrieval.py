"""Retrieve the most relevant pages for a question.

Pipeline, following the winning configuration of the original project:
    1. route the question to the company report(s) it names
    2. vector search: top 30 chunks in that company's index
    3. parent pages: map chunks to their pages, deduplicated, each page keeps its best chunk score
    4. LLM reranking: gpt-4o-mini scores pages 2 at a time (0 to 1),
       combined score = 0.7 * LLM score + 0.3 * vector score
    5. return the top 10 pages

Usage:
    uv run python -m deep_financial.service.retrieval \
        "Did AA Limited announce any new product launches?"
    uv run python -m deep_financial.service.retrieval --no-rerank "..."
"""

import argparse
import contextvars
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import faiss
import numpy as np

from deep_financial.config import get_openai, get_settings
from deep_financial.core.log import log_event
from deep_financial.core.telemetry import record_usage, timed
from deep_financial.model.domain import RetrievedPage
from deep_financial.paths import CLEAN_DIR, INDEX_DIR
from deep_financial.pipeline.ingest import embed
from deep_financial.prompts import RERANK_SYSTEM_PROMPT, rerank_user_prompt
from deep_financial.schema import BlockRankings
from deep_financial.service.bm25 import BM25, keyword_query, rrf
from deep_financial.service.routing import route

SAMPLE_CHUNKS = 30  # chunks taken from vector search before reranking
TOP_PAGES = 10  # pages returned after reranking
RERANK_BATCH = 4  # pages per reranking request (the original used 2, see docs/improvements.md)
RERANK_WORKERS = 8


@lru_cache
def _index(sha1: str) -> faiss.Index:
    return faiss.read_index(str(INDEX_DIR / f"{sha1}.faiss"))


@lru_cache
def _chunks(sha1: str) -> list[dict]:
    return json.loads((INDEX_DIR / f"{sha1}.chunks.json").read_text())


@lru_cache
def _pages(sha1: str) -> dict[int, str]:
    pages = json.loads((CLEAN_DIR / f"{sha1}.json").read_text())["pages"]
    return {p["page"]: p["text"] for p in pages}


@lru_cache
def _bm25(sha1: str) -> BM25:
    return BM25([c["text"] for c in _chunks(sha1)])


logger = logging.getLogger("deep_financial.retrieval")


def clear_caches() -> None:
    """Forget loaded indexes and pages, so the next question reads the files again."""
    for loader in (_index, _chunks, _pages, _bm25):
        loader.cache_clear()


def hybrid_search(
    sha1: str,
    query: str,
    query_vector: np.ndarray,
    k: int = SAMPLE_CHUNKS,
    company_names: tuple[str, ...] = (),
) -> list[RetrievedPage]:
    """Vector and BM25 chunk rankings merged with RRF, expanded to pages.

    A page is ranked by its best fused chunk. Its vector_score stays a cosine similarity (the
    reranking blend needs that scale), so BM25-only chunks are scored against the query vector.
    """
    index, chunks = _index(sha1), _chunks(sha1)
    _, ids = index.search(query_vector.reshape(1, -1), k)
    vector_ids = [int(i) for i in ids[0] if i >= 0]
    keyword_ids = [i for i, _ in _bm25(sha1).top(keyword_query(query, company_names), k)]
    fused = [i for i, _ in rrf([vector_ids, keyword_ids])][:k]
    pages = _pages(sha1)
    best: dict[int, float] = {}  # page -> best cosine among its fused chunks
    hits: dict[int, list[int]] = {}  # page -> ids of the chunks that hit it
    order: list[int] = []  # pages in fused rank order
    for i in fused:
        page = chunks[i]["page"]
        cosine = float(index.reconstruct(i) @ query_vector)
        if page not in best:
            order.append(page)
        best[page] = max(best.get(page, -1.0), cosine)
        hits.setdefault(page, []).append(i)
    return [RetrievedPage(sha1, p, pages[p], best[p], chunk_ids=hits[p]) for p in order]


def vector_search(
    sha1: str, query_vector: np.ndarray, k: int = SAMPLE_CHUNKS
) -> list[RetrievedPage]:
    """Top-k chunks, expanded to their parent pages (best chunk score per page)."""
    scores, ids = _index(sha1).search(query_vector.reshape(1, -1), k)
    best: dict[int, float] = {}
    hits: dict[int, list[int]] = {}  # page -> ids of the chunks that hit it
    for score, i in zip(scores[0], ids[0]):
        if i < 0:  # fewer than k chunks in the index
            continue
        page = _chunks(sha1)[i]["page"]
        best[page] = max(best.get(page, -1.0), float(score))
        hits.setdefault(page, []).append(int(i))
    pages = _pages(sha1)
    results = [RetrievedPage(sha1, p, pages[p], s, chunk_ids=hits[p]) for p, s in best.items()]
    return sorted(results, key=lambda r: r.score, reverse=True)


def _rank_batch(query: str, batch: list[RetrievedPage]) -> None:
    response = get_openai().chat.completions.parse(
        model=get_settings().llm_model,
        temperature=0,
        messages=[
            {"role": "system", "content": RERANK_SYSTEM_PROMPT},
            {"role": "user", "content": rerank_user_prompt(query, [p.text for p in batch])},
        ],
        response_format=BlockRankings,
    )
    record_usage("rerank", get_settings().llm_model, response.usage)
    rankings = response.choices[0].message.parsed.block_rankings
    log_event(
        logger,
        logging.DEBUG,
        "rerank.batch",
        pages=[p.page for p in batch],
        scores=[r.relevance_score for r in rankings],
    )
    by_number = {r.block_number: r for r in rankings}
    if sorted(by_number) != list(range(1, len(batch) + 1)):
        by_number = dict(enumerate(rankings, 1))  # numbers unusable, fall back to order
    for i, page in enumerate(batch, 1):
        ranking = by_number.get(i)
        page.llm_score = ranking.relevance_score if ranking else 0.0
        page.reasoning = ranking.reasoning if ranking else "missing ranking"


def rerank(query: str, pages: list[RetrievedPage]) -> list[RetrievedPage]:
    batches = [pages[i : i + RERANK_BATCH] for i in range(0, len(pages), RERANK_BATCH)]
    # Pool threads start with an empty context, so the request's usage tracker would be lost.
    # Give every task its own copy of this thread's context (one context cannot run twice at once).
    contexts = [contextvars.copy_context() for _ in batches]
    with ThreadPoolExecutor(max_workers=RERANK_WORKERS) as pool:
        list(pool.map(lambda job: job[0].run(_rank_batch, query, job[1]), zip(contexts, batches)))
    return sorted(pages, key=lambda r: r.score, reverse=True)


def retrieve(
    question: str, top_n: int = TOP_PAGES, use_rerank: bool = True, hybrid: bool | None = None
) -> list[RetrievedPage]:
    """Pages for a single-company question. Empty if the question names no known company."""
    companies = route(question)
    if not companies:
        return []
    if len(companies) > 1:
        raise NotImplementedError("questions about several companies are not supported yet")
    with timed("embed"):
        query_vector = embed([question])[0]
    if hybrid is None:
        hybrid = get_settings().hybrid_search
    with timed("vector_search"):
        if hybrid:
            pages = hybrid_search(
                companies[0].sha1, question, query_vector, company_names=companies[0].names
            )
        else:
            pages = vector_search(companies[0].sha1, query_vector)
    log_event(
        logger,
        logging.DEBUG,
        "retrieve.candidates",
        sha1=companies[0].sha1,
        pages=[
            {"page": p.page, "chunk_ids": p.chunk_ids, "vector": round(p.vector_score, 3)}
            for p in pages
        ],
    )
    if use_rerank:
        with timed("rerank"):
            pages = rerank(question, pages)
    top = pages[:top_n]
    log_event(
        logger,
        logging.INFO,
        "retrieve.ok",
        company=companies[0].name,
        sha1=companies[0].sha1,
        candidates=len(pages),
        reranked=use_rerank,
        hybrid=hybrid,
        pages=[
            {
                "page": p.page,
                "chunk_ids": p.chunk_ids,
                "vector": round(p.vector_score, 3),
                "llm": None if p.llm_score is None else round(p.llm_score, 2),
            }
            for p in top
        ],
    )
    return top


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("question")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--top", type=int, default=TOP_PAGES)
    args = parser.parse_args()

    pages = retrieve(
        args.question, top_n=args.top, use_rerank=not args.no_rerank, hybrid=args.hybrid
    )
    if not pages:
        print("no known company in the question")
    for p in pages:
        llm = "  -" if p.llm_score is None else f"{p.llm_score:.1f}"
        print(f"page {p.page:>3}  score={p.score:.3f}  vector={p.vector_score:.3f}  llm={llm}")
        if p.reasoning:
            print(f"          {p.reasoning[:150]}")


if __name__ == "__main__":
    main()
