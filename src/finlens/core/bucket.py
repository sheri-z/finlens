"""Where the deployed knowledge base keeps its files: a Google Cloud Storage bucket.

The deployed service and the update job are separate containers whose disks are erased on every
restart, so the files they share (the routing list, the cleaned pages, the chunk texts, uploaded
PDFs) live in a bucket. The vectors live in Zilliz Cloud (`service/vector_store.py`).

Layout of the bucket:
    kb/metadata.json, kb/subset.csv, kb/pages_clean/<sha1>.json, kb/indexes/<sha1>.chunks.json
                         what the service needs to answer; copied to its data directory
    uploads/<sha1>.pdf   reports waiting for the update job
    reports/<sha1>.pdf   reports the job has processed (kept as the source of the knowledge base)
    status.json          the state of the last update (written by the service and the job)

KB_BUCKET names the bucket. For tests and local runs, KB_BUCKET=file:///some/folder uses a
folder with the same layout instead, so the whole flow runs without Google Cloud.
"""

import base64
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from finlens.config import get_settings

KB_PREFIX = "kb/"
UPLOADS = "uploads/"
REPORTS = "reports/"
STATUS = "status.json"
# The job's stages skip a report whose outputs are newer than its inputs, so the knowledge base is
# uploaded in this order: cleaned pages, then chunk texts, then the routing list.
UPLOAD_ORDER = ("pages_clean/", "indexes/", "subset.csv", "metadata.json")


@dataclass(frozen=True)
class Blob:
    name: str
    md5: str  # base64, as Cloud Storage reports it
    updated: datetime


class Bucket(Protocol):
    def list(self, prefix: str) -> list[Blob]: ...
    def download(self, name: str, path: Path) -> None: ...
    def upload(self, path: Path, name: str) -> None: ...
    def read(self, name: str) -> bytes | None: ...
    def write(self, name: str, data: bytes) -> None: ...
    def delete(self, name: str) -> None: ...


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode()


class FolderBucket:
    """A folder with the layout of the bucket."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def list(self, prefix: str) -> list[Blob]:
        base = self.root / prefix
        if not base.exists():
            return []
        found = []
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            name = path.relative_to(self.root).as_posix()
            updated = datetime.fromtimestamp(path.stat().st_mtime, UTC)
            found.append(Blob(name, md5_of(path), updated))
        return found

    def download(self, name: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.root / name, path)

    def upload(self, path: Path, name: str) -> None:
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)  # a new modification time, like a new upload

    def read(self, name: str) -> bytes | None:
        path = self.root / name
        return path.read_bytes() if path.exists() else None

    def write(self, name: str, data: bytes) -> None:
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def delete(self, name: str) -> None:
        (self.root / name).unlink(missing_ok=True)


class GcsBucket:
    """A Google Cloud Storage bucket, with the credentials of the environment (the service
    account on Cloud Run, `gcloud auth application-default login` on a computer)."""

    def __init__(self, name: str):
        from google.cloud import storage  # only needed when a bucket is configured

        self._bucket = storage.Client().bucket(name)

    def list(self, prefix: str) -> list[Blob]:
        return [Blob(b.name, b.md5_hash, b.updated) for b in self._bucket.list_blobs(prefix=prefix)]

    def download(self, name: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._bucket.blob(name).download_to_filename(str(path))

    def upload(self, path: Path, name: str) -> None:
        self._bucket.blob(name).upload_from_filename(str(path))

    def read(self, name: str) -> bytes | None:
        blob = self._bucket.blob(name)
        return blob.download_as_bytes() if blob.exists() else None

    def write(self, name: str, data: bytes) -> None:
        self._bucket.blob(name).upload_from_string(data)

    def delete(self, name: str) -> None:
        blob = self._bucket.blob(name)
        if blob.exists():
            blob.delete()


def configured() -> bool:
    return bool(get_settings().kb_bucket)


@lru_cache(maxsize=1)
def bucket() -> Bucket:
    name = get_settings().kb_bucket
    if not name:
        raise RuntimeError("KB_BUCKET is not set")
    if name.startswith("file://"):
        return FolderBucket(Path(name.removeprefix("file://")))
    return GcsBucket(name.removeprefix("gs://"))


def download_knowledge_base(data_dir: Path, keep_times: bool = False) -> dict:
    """Make the files under kb/ of the bucket and the data directory the same.

    Only files whose content differs are downloaded, and local files that are no longer in the
    bucket are deleted. With `keep_times`, every file gets the time of its upload, which the job
    needs so that its stages see which reports are up to date.
    """
    blobs = bucket().list(KB_PREFIX)
    wanted = set()
    downloaded = 0
    for blob in blobs:
        relative = blob.name.removeprefix(KB_PREFIX)
        path = data_dir / relative
        wanted.add(path)
        if not path.exists() or md5_of(path) != blob.md5:
            bucket().download(blob.name, path)
            downloaded += 1
        if keep_times:
            stamp = blob.updated.timestamp()
            os.utime(path, (stamp, stamp))
    removed = 0
    for folder in ("pages_clean", "indexes"):
        for path in (data_dir / folder).glob("*.json") if (data_dir / folder).exists() else []:
            if path not in wanted:
                path.unlink()
                removed += 1
    return {"files": len(blobs), "downloaded": downloaded, "removed": removed}


def upload_knowledge_base(data_dir: Path, sha1s: list[str] | None = None) -> int:
    """Upload the files of the given reports (all reports if None) and the shared files.

    In UPLOAD_ORDER, so that the times in the bucket keep the job's skip rules right.
    """
    uploaded = 0
    for part in UPLOAD_ORDER:
        if part.endswith("/"):
            folder = data_dir / part
            suffix = ".json" if part == "pages_clean/" else ".chunks.json"
            names = sorted(folder.glob(f"*{suffix}")) if folder.exists() else []
            for path in names:
                sha1 = path.name.removesuffix(suffix)
                if sha1s is None or sha1 in sha1s:
                    bucket().upload(path, KB_PREFIX + part + path.name)
                    uploaded += 1
        elif (data_dir / part).exists():
            bucket().upload(data_dir / part, KB_PREFIX + part)
            uploaded += 1
    return uploaded


def delete_report_files(sha1: str) -> None:
    for name in (
        f"{KB_PREFIX}pages_clean/{sha1}.json",
        f"{KB_PREFIX}indexes/{sha1}.chunks.json",
        f"{UPLOADS}{sha1}.pdf",
        f"{REPORTS}{sha1}.pdf",
    ):
        bucket().delete(name)


def read_status() -> dict | None:
    data = bucket().read(STATUS)
    return json.loads(data) if data else None


def write_status(status: dict) -> None:
    bucket().write(STATUS, json.dumps(status, ensure_ascii=False).encode())
