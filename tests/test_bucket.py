import io
import json
import os

import pytest
from fastapi.testclient import TestClient

from finlens.core import bucket
from finlens.pipeline import cloud_job, update
from finlens.router import deps
from finlens.service import knowledge_base, routing

HEADERS = {"X-API-Key": "test-api-key"}  # set in conftest.py


@pytest.fixture
def folder_bucket(tmp_path, monkeypatch):
    """KB_BUCKET pointing at a folder, so the deployed flow runs without Google Cloud."""
    from finlens.config import get_settings

    root = tmp_path / "bucket"
    monkeypatch.setattr(get_settings(), "kb_bucket", f"file://{root}")
    bucket.bucket.cache_clear()
    yield root
    bucket.bucket.cache_clear()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_download_copies_changed_files_and_removes_stale_ones(folder_bucket, tmp_path):
    write(folder_bucket / "kb/metadata.json", "[]")
    write(folder_bucket / "kb/pages_clean/a.json", "page a")
    data = tmp_path / "data"
    write(data / "pages_clean/old.json", "a report that was removed")
    first = bucket.download_knowledge_base(data)
    assert first == {"files": 2, "downloaded": 2, "removed": 1}
    assert (data / "pages_clean/a.json").read_text() == "page a"
    assert not (data / "pages_clean/old.json").exists()
    second = bucket.download_knowledge_base(data)
    assert second["downloaded"] == 0  # same content, nothing to copy


def test_download_can_keep_the_upload_times(folder_bucket, tmp_path):
    blob = write(folder_bucket / "kb/pages_clean/a.json", "page a")
    os.utime(blob, (1_000_000, 1_000_000))
    data = tmp_path / "data"
    bucket.download_knowledge_base(data, keep_times=True)
    assert (data / "pages_clean/a.json").stat().st_mtime == 1_000_000


def test_upload_puts_the_routing_list_last(folder_bucket, tmp_path):
    data = tmp_path / "data"
    write(data / "pages_clean/a.json", "p")
    write(data / "indexes/a.chunks.json", "[]")
    write(data / "metadata.json", "[]")
    write(data / "subset.csv", "sha1\n")
    order = []
    original = bucket.FolderBucket.upload

    def recording_upload(self, path, name):
        order.append(name)
        original(self, path, name)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bucket.FolderBucket, "upload", recording_upload)
        assert bucket.upload_knowledge_base(data) == 4
    assert order == [
        "kb/pages_clean/a.json",
        "kb/indexes/a.chunks.json",
        "kb/subset.csv",
        "kb/metadata.json",
    ]


@pytest.fixture
def deployed(folder_bucket, tmp_path, monkeypatch, vector_db):
    """The service and the job, each with its own data directory, sharing a folder bucket."""
    service_dir, job_dir = tmp_path / "service", tmp_path / "job"
    for folder in (service_dir, job_dir):
        folder.mkdir()
    # the service side
    for name in ("PDF_DIR", "PARSED_DIR", "PAGES_DIR", "CLEAN_DIR", "INDEX_DIR"):
        monkeypatch.setattr(update, name, service_dir / name.lower())
    monkeypatch.setattr(update, "SUBSET_PATH", service_dir / "subset.csv")
    monkeypatch.setattr(update, "METADATA_PATH", service_dir / "metadata.json")
    monkeypatch.setattr(knowledge_base, "DATA_DIR", service_dir)
    monkeypatch.setattr(knowledge_base, "PDF_DIR", service_dir / "pdf_dir")
    monkeypatch.setattr(knowledge_base, "SUBSET_PATH", service_dir / "subset.csv")
    monkeypatch.setattr(knowledge_base, "METADATA_PATH", service_dir / "metadata.json")
    monkeypatch.setattr(routing, "METADATA_PATH", service_dir / "metadata.json")
    monkeypatch.setattr(knowledge_base, "_synced_update", None)
    monkeypatch.setattr(deps, "limiter", deps.Limiter())
    write(service_dir / "metadata.json", "[]")
    routing.clear_cache()

    # the job side: a fake of the four stages that writes what they would write
    monkeypatch.setattr(cloud_job, "DATA_DIR", job_dir)
    monkeypatch.setattr(cloud_job, "PDF_DIR", job_dir / "pdf_reports")
    monkeypatch.setattr(cloud_job, "METADATA_PATH", job_dir / "metadata.json")

    def fake_refresh(on_stage=None, ingest=None):
        rows = (job_dir / "subset.csv").read_text().splitlines()[1:]
        docs = []
        for row in rows:
            sha1, _, name = row.split(",")[:3]
            write(job_dir / f"pages_clean/{sha1}.json", json.dumps({"pages": []}))
            write(job_dir / f"indexes/{sha1}.chunks.json", "[]")
            docs.append(
                {"sha1": sha1, "organizer": {"company_name": name}, "routing_names": [name]}
            )
        write(job_dir / "metadata.json", json.dumps(docs))

    monkeypatch.setattr(cloud_job, "refresh", fake_refresh)
    started = []
    monkeypatch.setattr(knowledge_base, "run_cloud_job", lambda: started.append(1) or "exec-1")
    yield TestClient(app_without_startup()), started
    routing.clear_cache()


def app_without_startup():
    from finlens.main import app

    return app


def test_an_upload_goes_through_the_bucket_and_the_job(deployed, folder_bucket):
    client, started = deployed
    files = {"file": ("r.pdf", io.BytesIO(b"%PDF-1.4 a new report"), "application/pdf")}
    form = {"name": "Acme Corp.", "currency": "USD", "industry": "Technology"}
    response = client.post("/reports", headers=HEADERS, data=form, files=files)
    assert response.status_code == 202
    sha1 = response.json()["sha1"]
    # the service put the PDF and the new list into the bucket, and started the job
    assert (folder_bucket / f"uploads/{sha1}.pdf").exists()
    assert "Acme Corp." in (folder_bucket / "kb/subset.csv").read_text()
    assert started == [1]
    assert client.get("/reload/status", headers=HEADERS).json()["state"] == "running"
    # the job runs
    result = cloud_job.run_job()
    assert result["reports"] == [sha1]
    assert (folder_bucket / f"reports/{sha1}.pdf").exists()
    assert not (folder_bucket / f"uploads/{sha1}.pdf").exists()
    # the service sees "done", copies the new files and reloads
    status = client.get("/reload/status", headers=HEADERS).json()
    assert status["state"] == "done"
    assert [c.name for c in routing.companies()] == ["Acme Corp."]


def test_removing_a_report_updates_the_bucket(deployed, folder_bucket):
    client, _ = deployed
    files = {"file": ("r.pdf", io.BytesIO(b"%PDF-1.4 to be removed"), "application/pdf")}
    form = {"name": "Gone Ltd", "currency": "USD", "industry": "Technology"}
    sha1 = client.post("/reports", headers=HEADERS, data=form, files=files).json()["sha1"]
    cloud_job.run_job()
    client.get("/reload/status", headers=HEADERS)
    assert client.delete(f"/reports/{sha1[:8]}", headers=HEADERS).json() == {"removed": sha1}
    assert "Gone Ltd" not in (folder_bucket / "kb/subset.csv").read_text()
    assert json.loads((folder_bucket / "kb/metadata.json").read_text()) == []
    assert not (folder_bucket / f"kb/pages_clean/{sha1}.json").exists()
    assert routing.companies() == []


def test_a_job_that_cannot_start_is_reported(deployed, folder_bucket, monkeypatch):
    client, _ = deployed

    def refused():
        raise RuntimeError("permission denied")

    monkeypatch.setattr(knowledge_base, "run_cloud_job", refused)
    files = {"file": ("r.pdf", io.BytesIO(b"%PDF-1.4 x"), "application/pdf")}
    form = {"name": "Acme Corp.", "currency": "USD", "industry": "Technology"}
    with pytest.raises(RuntimeError):
        client.post("/reports", headers=HEADERS, data=form, files=files)
    status = bucket.read_status()
    assert status["state"] == "failed"
    assert "permission denied" in status["error"]
