"""The vector database: Milvus.

Every report has its own collection, `report_<sha1>`, with one row per chunk:
    id       the position of the chunk in `indexes/<sha1>.chunks.json` (so a chunk id in the log
             leads straight to its text)
    vector   the embedding (1536 numbers), compared by inner product (cosine, as the vectors are
             unit length)
    page     the page the chunk is on

By default the database is Milvus Lite: one file, `milvus.db` in the data directory, opened by the
service itself. It needs no server, and it can be opened by one process at a time, so a second
process (an evaluation, `pipeline.update`) fails while the API is running. Set MILVUS_URI to a
server or to Zilliz Cloud (and MILVUS_TOKEN) to lift that limit; the code is the same.
"""

import logging
import threading
from dataclasses import dataclass

import numpy as np
from pymilvus import MilvusClient

from finlens.config import get_settings
from finlens.core.log import log_event
from finlens.paths import MILVUS_PATH

DIMENSION = 1536  # text-embedding-3-small
INSERT_BATCH = 500
logger = logging.getLogger("finlens.vector_store")
_loaded: set[str] = set()  # collections loaded into memory by this process


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    page: int
    score: float


def collection_name(sha1: str) -> str:
    return f"report_{sha1}"


_client: MilvusClient | None = None
_lock = threading.Lock()  # the questions of an evaluation run in several threads


def _connect() -> MilvusClient:
    settings = get_settings()
    if settings.milvus_uri:
        token = settings.milvus_token.get_secret_value() if settings.milvus_token else ""
        return MilvusClient(uri=settings.milvus_uri, token=token)
    MILVUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    return MilvusClient(str(MILVUS_PATH))


def client() -> MilvusClient:
    """The one connection of this process. Milvus Lite lets only one open the file, so two
    threads asking at the same time must not each open it."""
    global _client
    with _lock:
        if _client is None:
            _client = _connect()
        return _client


def reset() -> None:
    """Close the connection. The next call opens it again (lets another process use the file)."""
    global _client
    with _lock:
        if _client is not None:
            _client.close()
        _client = None
        _loaded.clear()


def _load(sha1: str) -> None:
    """A collection that was stored by an earlier process is on disk only; load it to search it."""
    name = collection_name(sha1)
    with _lock:
        if name in _loaded:
            return
    client().load_collection(name)
    with _lock:
        _loaded.add(name)


def warm(sha1: str) -> int:
    """Search one report with one of its own vectors. Returns the hits (0 means the data is broken).

    A collection can exist while its data files are missing (this happened when a deployment left
    them out), so opening it is not enough: only a search shows that the vectors are there.
    """
    _load(sha1)
    first = client().query(
        collection_name(sha1), filter="id >= 0", limit=1, output_fields=["vector"]
    )
    if not first:
        return 0
    return len(search(sha1, np.array(first[0]["vector"], dtype="float32"), 3))


def has_report(sha1: str, chunks: int | None = None) -> bool:
    """True if the report is stored, and (if `chunks` is given) with that many chunks."""
    name = collection_name(sha1)
    if not client().has_collection(name):
        return False
    return chunks is None or client().get_collection_stats(name)["row_count"] == chunks


def drop_report(sha1: str) -> None:
    if client().has_collection(collection_name(sha1)):
        client().drop_collection(collection_name(sha1))
    _loaded.discard(collection_name(sha1))


def store_report(sha1: str, vectors: np.ndarray, pages: list[int]) -> None:
    """Store the chunks of a report, replacing what was stored before."""
    assert len(vectors) == len(pages)
    drop_report(sha1)
    name = collection_name(sha1)
    client().create_collection(name, dimension=vectors.shape[1], metric_type="IP", auto_id=False)
    rows = [
        {"id": i, "vector": vectors[i].tolist(), "page": int(pages[i])} for i in range(len(pages))
    ]
    for start in range(0, len(rows), INSERT_BATCH):
        client().insert(name, rows[start : start + INSERT_BATCH])
    _loaded.add(name)  # a collection that was just filled is loaded
    log_event(logger, logging.DEBUG, "vector_store.stored", sha1=sha1, chunks=len(rows))


def search(sha1: str, query_vector: np.ndarray, k: int) -> list[Hit]:
    """The k chunks of a report closest to the query, best first."""
    _load(sha1)
    result = client().search(
        collection_name(sha1),
        data=[query_vector.tolist()],
        limit=k,
        output_fields=["page"],
        search_params={"metric_type": "IP"},
    )
    return [Hit(h["id"], int(h["entity"]["page"]), float(h["distance"])) for h in result[0]]


def vectors_of(sha1: str, chunk_ids: list[int]) -> np.ndarray:
    """The stored vectors of some chunks, one row per id, in the order of `chunk_ids`."""
    _load(sha1)
    rows = client().get(collection_name(sha1), ids=chunk_ids, output_fields=["vector"])
    by_id = {row["id"]: row["vector"] for row in rows}
    return np.array([by_id[i] for i in chunk_ids], dtype="float32")


def stored_reports() -> list[str]:
    return [n.removeprefix("report_") for n in client().list_collections()]
