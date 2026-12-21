"""Chunk cleaned pages, embed them, and store the vectors in Milvus, one collection per company.

Following the original approach:
    - chunks never cross page boundaries, and each chunk records its page number,
      so retrieval can later expand a hit to its full parent page
    - 300-token chunks with 50-token overlap, split recursively on Markdown structure
    - one Milvus collection per report (`service/vector_store.py`): exact search, and inner
      product equals cosine similarity because OpenAI embeddings are unit length
Output:
    milvus.db                   the vectors (Milvus Lite); row i belongs to chunk i
    indexes/<sha1>.chunks.json  [{"id", "page", "text"}], the text of every chunk

Usage:
    # skips reports whose index is up to date
    uv run python -m deep_financial.pipeline.ingest
    uv run python -m deep_financial.pipeline.ingest --force   # embed everything again
"""

import argparse
import json

import numpy as np
import tiktoken
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from deep_financial.paths import CLEAN_DIR, INDEX_DIR, is_fresh
from deep_financial.service import vector_store
from deep_financial.service.embedding import embed

CHUNK_TOKENS = 300
OVERLAP_TOKENS = 50
EMBED_PRICE_PER_M = 0.02  # USD per 1M tokens, text-embedding-3-small

ENCODING = tiktoken.get_encoding("cl100k_base")  # tokenizer of the embedding models

SPLITTER = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=CHUNK_TOKENS,
    chunk_overlap=OVERLAP_TOKENS,
    separators=RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN),
)


def chunk_pages(pages: list[dict]) -> list[dict]:
    chunks = []
    for page in pages:
        for text in SPLITTER.split_text(page["text"]):
            chunks.append({"id": len(chunks), "page": page["page"], "text": text})
    return chunks


def ingest_all(force: bool = False) -> int:
    """Chunk, embed and store every report that is new or changed. Returns the tokens embedded."""
    paths = sorted(CLEAN_DIR.glob("*.json"))
    if not paths:
        raise SystemExit(f"nothing in {CLEAN_DIR}; run deep_financial.pipeline.clean first")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    total_tokens = 0
    for path in paths:
        sha1 = path.stem
        chunks_path = INDEX_DIR / f"{sha1}.chunks.json"
        up_to_date = is_fresh([chunks_path], [path]) and vector_store.has_report(
            sha1, len(json.loads(chunks_path.read_text()))
        )
        if not force and up_to_date:
            print(f"{sha1[:8]}  skip (index is up to date)")
            continue
        pages = json.loads(path.read_text())["pages"]
        chunks = chunk_pages(pages)
        tokens = [len(ENCODING.encode(c["text"])) for c in chunks]
        total_tokens += sum(tokens)

        vectors = embed([c["text"] for c in chunks])
        vector_store.store_report(sha1, vectors, [c["page"] for c in chunks])
        chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2))
        print(
            f"{sha1[:8]}  {len(pages):>4} pages  {len(chunks):>5} chunks  "
            f"tokens/chunk avg={np.mean(tokens):.0f} max={max(tokens)}"
        )

    print(f"embedded {total_tokens:,} tokens, about ${total_tokens / 1e6 * EMBED_PRICE_PER_M:.3f}")
    return total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="embed reports that are already done")
    args = parser.parse_args()
    ingest_all(force=args.force)


if __name__ == "__main__":
    main()
