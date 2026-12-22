"""One-time move of the vectors from the FAISS files to the Milvus database. No new embeddings.

Reads `indexes/<sha1>.faiss`, stores the same vectors in `milvus.db`, then checks that a search
in Milvus returns the same chunks with the same scores as the FAISS search it replaces.
FAISS is no longer a dependency of the project, so run it with a temporary one:

    RAG_DATA_DIR=data/erc2_full uv run --with faiss-cpu python scripts/migrate_faiss_to_milvus.py
"""

import json
import time

import faiss
import numpy as np

from finlens.paths import INDEX_DIR
from finlens.service import vector_store

CHECK_QUERIES = 5  # per report: stored vectors, slightly perturbed, used as queries
TOP_K = 30


def main() -> None:
    rng = np.random.default_rng(0)
    paths = sorted(INDEX_DIR.glob("*.faiss"))
    print(f"{len(paths)} FAISS indexes in {INDEX_DIR}")
    milvus = vector_store.client()
    old = [n for n in milvus.list_collections() if n.startswith("report_")]
    for name in old:  # the earlier layout: one collection per report
        milvus.drop_collection(name)
    if old:
        print(f"dropped {len(old)} collections of the earlier one-collection-per-report layout")
    start = time.perf_counter()
    worst_score_gap, mismatches, checked = 0.0, 0, 0
    for number, path in enumerate(paths, 1):
        sha1 = path.stem
        index = faiss.read_index(str(path))
        chunks = json.loads((INDEX_DIR / f"{sha1}.chunks.json").read_text())
        assert index.ntotal == len(chunks), f"{sha1}: {index.ntotal} vectors, {len(chunks)} chunks"
        if not vector_store.has_report(sha1, chunks=index.ntotal):
            vectors = index.reconstruct_n(0, index.ntotal)
            vector_store.store_report(sha1, vectors, [c["page"] for c in chunks])
        # compare the two searches
        for i in rng.integers(0, index.ntotal, size=CHECK_QUERIES):
            query = index.reconstruct(int(i)) + rng.normal(scale=0.01, size=index.d).astype(
                "float32"
            )
            query /= np.linalg.norm(query)
            scores, ids = index.search(query.reshape(1, -1), TOP_K)
            hits = vector_store.search(sha1, query, TOP_K)
            expected = [int(x) for x in ids[0] if x >= 0]
            checked += 1
            if {h.chunk_id for h in hits} != set(expected):
                mismatches += 1  # a different set of chunks, not just a different order
            worst_score_gap = max(
                worst_score_gap, max(abs(h.score - s) for h, s in zip(hits, scores[0]))
            )
        if number % 10 == 0 or number == len(paths):
            print(f"  {number}/{len(paths)}  {time.perf_counter() - start:.0f} s", flush=True)
    print(f"{checked} searches compared: {mismatches} with a different set of top {TOP_K} chunks")
    print(f"largest score difference: {worst_score_gap:.2e}")
    print(f"reports in the vector database: {len(vector_store.stored_reports())}")


if __name__ == "__main__":
    main()
