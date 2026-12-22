import csv
import io
import time

import pytest
from fastapi.testclient import TestClient

from finlens.main import app
from finlens.pipeline import update
from finlens.router import deps
from finlens.service import knowledge_base

HEADERS = {"X-API-Key": "test-api-key"}  # set in conftest.py
PDF = b"%PDF-1.4 fake report"
FORM = {"name": "Acme Corp.", "currency": "usd", "industry": "Technology"}


@pytest.fixture
def client(routing_metadata, vector_db, tmp_path, monkeypatch):
    """The API on an empty knowledge base folder, with the slow stages replaced by fakes."""
    for name in ("PDF_DIR", "PARSED_DIR", "PAGES_DIR", "CLEAN_DIR", "INDEX_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(update, name, folder)
    monkeypatch.setattr(update, "SUBSET_PATH", tmp_path / "subset.csv")
    monkeypatch.setattr(update, "METADATA_PATH", tmp_path / "metadata.json")
    monkeypatch.setattr(knowledge_base, "DATA_DIR", tmp_path)
    monkeypatch.setattr(deps, "limiter", deps.Limiter())  # every test starts with a fresh count
    monkeypatch.setattr(knowledge_base, "parsing_available", lambda: True)
    monkeypatch.setattr(knowledge_base, "refresh", lambda on_stage, ingest=None: None)
    knowledge_base._job.__dict__.update(knowledge_base.UpdateJob().__dict__)
    yield TestClient(app), tmp_path
    knowledge_base._job.__dict__.update(knowledge_base.UpdateJob().__dict__)


def upload(client, data=PDF, **form):
    files = {"file": ("report.pdf", io.BytesIO(data), "application/pdf")}
    return client.post("/reports", headers=HEADERS, data={**FORM, **form}, files=files)


def wait_until_finished():
    for _ in range(100):
        if knowledge_base.get_status().state != "running":
            return
        time.sleep(0.02)
    raise AssertionError("the update did not finish")


def test_an_uploaded_report_is_listed_and_the_update_starts(client):
    api, folder = client
    response = upload(api)
    assert response.status_code == 202
    body = response.json()
    assert len(body["sha1"]) == 40
    assert (folder / "pdf_dir" / f"{body['sha1']}.pdf").read_bytes() == PDF
    rows = list(csv.DictReader(open(folder / "subset.csv")))
    assert [(r["company_name"], r["cur"], r["major_industry"]) for r in rows] == [
        ("Acme Corp.", "USD", "Technology")  # the currency is upper-cased
    ]
    wait_until_finished()
    assert knowledge_base.get_status().state == "done"
    assert not list((folder / "uploads").iterdir())  # the temporary upload is gone


def test_the_key_is_required(client):
    api, _ = client
    files = {"file": ("r.pdf", io.BytesIO(PDF), "application/pdf")}
    assert api.post("/reports", data=FORM, files=files).status_code == 401
    assert api.delete("/reports/abcd").status_code == 401


def test_a_file_that_is_not_a_pdf_is_refused(client):
    api, folder = client
    assert upload(api, data=b"just text").status_code == 415
    assert not list((folder / "pdf_dir").iterdir())


def test_a_wrong_form_is_refused(client):
    api, _ = client
    assert upload(api, currency="EURO").status_code == 422
    assert upload(api, industry="Gardening").status_code == 422
    assert upload(api, name="x").status_code == 422


def test_an_upload_that_is_too_large_is_refused(client, monkeypatch):
    from finlens.router import reports

    api, _ = client
    monkeypatch.setattr(reports, "MAX_UPLOAD_BYTES", 10)
    assert upload(api).status_code == 413


def test_without_docling_the_upload_is_refused_before_anything_is_stored(client, monkeypatch):
    api, folder = client
    monkeypatch.setattr(knowledge_base, "parsing_available", lambda: False)
    assert upload(api).status_code == 501
    assert not list((folder / "pdf_dir").iterdir())


def test_a_second_upload_while_an_update_runs_is_refused(client):
    api, _ = client
    knowledge_base._job.state = "running"
    assert upload(api).status_code == 409


def test_replacing_a_report_removes_the_old_one(client):
    api, folder = client
    first = upload(api, data=PDF + b" one").json()["sha1"]
    wait_until_finished()
    second = upload(api, data=PDF + b" two", replaces=first[:10]).json()["sha1"]
    wait_until_finished()
    rows = list(csv.DictReader(open(folder / "subset.csv")))
    assert [r["sha1"] for r in rows] == [second]
    assert not (folder / "pdf_dir" / f"{first}.pdf").exists()


def test_replacing_a_report_that_does_not_exist_is_a_404(client):
    api, _ = client
    assert upload(api, replaces="zzzz").status_code == 404


def test_delete_removes_the_report_and_an_unknown_one_is_a_404(client):
    api, folder = client
    sha1 = upload(api).json()["sha1"]
    wait_until_finished()
    assert api.delete(f"/reports/{sha1[:8]}", headers=HEADERS).json() == {"removed": sha1}
    assert list(csv.DictReader(open(folder / "subset.csv"))) == []
    assert api.delete("/reports/zzzz", headers=HEADERS).status_code == 404
