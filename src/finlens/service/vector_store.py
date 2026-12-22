"""The vector database: Milvus, one collection `chunks` for all reports.

One row per chunk:
    pk        "<sha1>:<chunk_id>", the primary key
    sha1      the report
    chunk_id  the position of the chunk in `indexes/<sha1>.chunks.json`, so a chunk id in the log
              leads straight to its text
    page      the page the chunk is on
    vector    the embedding (1536 numbers), compared by inner product (cosine, as the vectors are
              unit length)

A search is limited to one report with a filter on `sha1`. One collection, not one per report,
because the free tier of Zilliz Cloud allows 5 collections and there are 100 reports.

Where the database is:
    MILVUS_URI empty   Milvus Lite, the folder `milvus.db` in the data directory. No server, but one
                       process at a time can open it
    MILVUS_URI set     a Milvus server or Zilliz Cloud (with MILVUS_TOKEN). Shared by every process,
                       which the deployed service and its update job need
"""

import logging
import re
import threading
from dataclasses import dataclass

import numpy as np
from pymilvus import DataType, MilvusClient

from finlens.config import get_settings
from finlens.core.log import log_event
from finlens.paths import MILVUS_PATH

COLLECTION = "chunks"
DIMENSION = 1536  # text-embedding-3-small
INSERT_BATCH = 500
SHA1 = re.compile(r"^[0-9a-f]{40}$")
logger = logging.getLogger("finlens.vector_store")

_client: MilvusClient | None = None
_ready = False  # the collection exists and is loaded
_lock = threading.Lock()  # the questions of an evaluation run in several threads


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    page: int
    score: float


def _check(sha1: str) -> str:
    """A sha1 goes into a filter expression, so only 40 hex digits are accepted."""
    if not SHA1.match(sha1):
        raise ValueError(f"not a sha1: {sha1!r}")
    return sha1


def _connect() -> MilvusClient:
    settings = get_settings()
    if settings.milvus_uri:
        token = settings.milvus_token.get_secret_value() if settings.milvus_token else ""
        return MilvusClient(uri=settings.milvus_uri, token=token)
    MILVUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    return MilvusClient(str(MILVUS_PATH))


def _create(milvus: MilvusClient) -> None:
    schema = milvus.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("pk", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("sha1", DataType.VARCHAR, max_length=40)
    schema.add_field("chunk_id", DataType.INT64)
    schema.add_field("page", DataType.INT64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIMENSION)
    index = milvus.prepare_index_params()
    index.add_index(field_name="sha1", index_type="INVERTED")  # the filter of every search
    index.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="IP")
    milvus.create_collection(COLLECTION, schema=schema, index_params=index)
    log_event(logger, logging.INFO, "vector_store.created", collection=COLLECTION)


def client() -> MilvusClient:
    """The one connection of this process, with the collection created and loaded.

    Milvus Lite lets only one client open the folder, so two threads asking at the same time must
    not each open it.
    """
    global _client, _ready
    with _lock:
        if _client is None:
            _client = _connect()
        if not _ready:
            if not _client.has_collection(COLLECTION):
                _create(_client)
            _client.load_collection(COLLECTION)
            _ready = True
        return _client


def reset() -> None:
    """Close the connection. The next call opens it again (lets another process use the file)."""
    global _client, _ready
    with _lock:
        if _client is not None:
            _client.close()
        _client = None
        _ready = False


def count(sha1: str) -> int:
    rows = client().query(
        COLLECTION, filter=f'sha1 == "{_check(sha1)}"', output_fields=["count(*)"]
    )
    return int(rows[0]["count(*)"]) if rows else 0


def has_report(sha1: str, chunks: int | None = None) -> bool:
    """True if the report is stored, and (if `chunks` is given) with that many chunks."""
    stored = count(sha1)
    return stored > 0 if chunks is None else stored == chunks


def drop_report(sha1: str) -> None:
    client().delete(COLLECTION, filter=f'sha1 == "{_check(sha1)}"')


def store_report(sha1: str, vectors: np.ndarray, pages: list[int]) -> None:
    """Store the chunks of a report, replacing what was stored before."""
    assert len(vectors) == len(pages)
    drop_report(sha1)
    rows = [
        {
            "pk": f"{sha1}:{i}",
            "sha1": sha1,
            "chunk_id": i,
            "page": int(pages[i]),
            "vector": vectors[i].tolist(),
        }
        for i in range(len(pages))
    ]
    for start in range(0, len(rows), INSERT_BATCH):
        client().insert(COLLECTION, rows[start : start + INSERT_BATCH])
    log_event(logger, logging.DEBUG, "vector_store.stored", sha1=sha1, chunks=len(rows))


def search(sha1: str, query_vector: np.ndarray, k: int) -> list[Hit]:
    """The k chunks of one report closest to the query, best first."""
    result = client().search(
        COLLECTION,
        data=[query_vector.tolist()],
        filter=f'sha1 == "{_check(sha1)}"',
        limit=k,
        output_fields=["chunk_id", "page"],
        search_params={"metric_type": "IP"},
    )
    return [
        Hit(int(h["entity"]["chunk_id"]), int(h["entity"]["page"]), float(h["distance"]))
        for h in result[0]
    ]


def vectors_of(sha1: str, chunk_ids: list[int]) -> np.ndarray:
    """The stored vectors of some chunks, one row per id, in the order of `chunk_ids`."""
    keys = [f"{_check(sha1)}:{i}" for i in chunk_ids]
    rows = client().get(COLLECTION, ids=keys, output_fields=["chunk_id", "vector"])
    by_id = {int(row["chunk_id"]): row["vector"] for row in rows}
    return np.array([by_id[i] for i in chunk_ids], dtype="float32")


def stored_reports() -> list[str]:
    """The reports that have vectors (chunk 0 of each)."""
    rows = client().query(COLLECTION, filter="chunk_id == 0", output_fields=["sha1"], limit=16384)
    return sorted({row["sha1"] for row in rows})


def warm(sha1: str) -> int:
    """Search one report with one of its own vectors. Returns the hits (0 means the data is broken).

    The collection can exist while its data is missing (this happened when a deployment left the
    data files out), so a real search is the only proof that the vectors are there.
    """
    first = client().get(COLLECTION, ids=[f"{_check(sha1)}:0"], output_fields=["vector"])
    if not first:
        return 0
    return len(search(sha1, np.array(first[0]["vector"], dtype="float32"), 3))
