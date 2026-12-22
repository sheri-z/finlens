import time

import pytest
from fastapi.testclient import TestClient

from finlens.main import app
from finlens.pipeline.update import UpdateFailed
from finlens.service import knowledge_base, vector_store

HEADERS = {"X-API-Key": "test-api-key"}  # set in conftest.py


@pytest.fixture
def client(routing_metadata):
    return TestClient(app)


@pytest.fixture(autouse=True)
def reset_job():
    knowledge_base._job.__dict__.update(knowledge_base.UpdateJob().__dict__)
    yield
    knowledge_base._job.__dict__.update(knowledge_base.UpdateJob().__dict__)


def wait_until_finished():
    for _ in range(100):
        if knowledge_base.get_status().state != "running":
            return
        time.sleep(0.02)
    raise AssertionError("the update did not finish")


def test_reload_without_parse_reads_the_files_again(client):
    response = client.post("/reload", headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"companies": 3}


def test_reload_needs_the_api_key(client):
    assert client.post("/reload").status_code == 401
    assert client.get("/reload/status").status_code == 401


def test_parse_is_refused_where_docling_is_not_installed(client, monkeypatch):
    monkeypatch.setattr(knowledge_base, "parsing_available", lambda: False)
    response = client.post("/reload?parse=true", headers=HEADERS)
    assert response.status_code == 501
    assert "Docling" in response.json()["detail"]


def test_parse_runs_in_the_background_and_reloads_when_done(client, monkeypatch):
    stages = []
    monkeypatch.setattr(knowledge_base, "parsing_available", lambda: True)

    def fake_refresh(on_stage, ingest=None):
        for stage in ["parse", "clean", "tag", "ingest"]:
            stages.append(stage)
            on_stage(stage, {"seconds": 0.0})

    monkeypatch.setattr(knowledge_base, "refresh", fake_refresh)
    response = client.post("/reload?parse=true", headers=HEADERS)
    assert response.status_code == 202
    assert response.json()["state"] == "running"
    wait_until_finished()
    status = client.get("/reload/status", headers=HEADERS).json()
    assert status["state"] == "done"
    assert status["stage"] == "ingest"
    assert status["companies"] == 3
    assert stages == ["parse", "clean", "tag", "ingest"]


def test_a_failed_stage_is_reported_and_does_not_reload(client, monkeypatch):
    monkeypatch.setattr(knowledge_base, "parsing_available", lambda: True)

    def failing_refresh(on_stage, ingest=None):
        raise UpdateFailed("stage 'parse' failed; see build.log")

    monkeypatch.setattr(knowledge_base, "refresh", failing_refresh)
    client.post("/reload?parse=true", headers=HEADERS)
    wait_until_finished()
    status = client.get("/reload/status", headers=HEADERS).json()
    assert status["state"] == "failed"
    assert "parse" in status["error"]
    assert status["companies"] is None


def test_a_second_update_is_refused_while_one_runs(client, monkeypatch):
    monkeypatch.setattr(knowledge_base, "parsing_available", lambda: True)
    knowledge_base._job.state = "running"
    response = client.post("/reload?parse=true", headers=HEADERS)
    assert response.status_code == 409


def test_ready_is_503_while_the_vector_database_is_empty(client, vector_db):
    assert client.get("/ready").status_code == 503


def test_ready_checks_the_company_list_and_the_vector_database(client, vector_db):
    import numpy as np

    for sha1 in ("aa" * 20, "bb" * 20, "cc" * 20):  # the reports of the routing_metadata fixture
        vector_store.store_report(
            sha1, np.eye(3, vector_store.DIMENSION, dtype="float32"), [1, 1, 2]
        )
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "companies": 3, "vector_reports": 3}
