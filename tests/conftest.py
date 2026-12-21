"""Shared test setup. Tests never call external APIs and need no data in data/."""

import json
import os

import pytest

# Settings require a key; tests never use it. An environment variable takes precedence over .env.
os.environ["OPENAI_API_KEY"] = "test-key-not-used"
os.environ["API_KEY"] = "test-api-key"


@pytest.fixture
def routing_metadata(tmp_path, monkeypatch):
    """A small metadata.json for the router, independent of the real knowledge base."""
    from deep_financial.service import routing

    docs = [
        {
            "sha1": "aa" * 20,
            "organizer": {"company_name": "AA Limited"},
            "routing_names": ["AA Limited", "AA", "AA plc"],
        },
        {
            "sha1": "bb" * 20,
            "organizer": {"company_name": "HCA Healthcare, Inc."},
            "routing_names": ["HCA Healthcare, Inc.", "HCA Healthcare", "HCA", "NYSE: HCA"],
        },
        {
            "sha1": "cc" * 20,
            "organizer": {"company_name": "Albany International Corp."},
            "routing_names": ["Albany International Corp.", "Albany International", "AIN"],
        },
    ]
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(docs))
    monkeypatch.setattr(routing, "METADATA_PATH", path)
    routing._patterns.cache_clear()
    yield
    routing._patterns.cache_clear()


@pytest.fixture
def vector_db(tmp_path, monkeypatch):
    """An empty Milvus Lite database in a temporary folder, instead of the real one."""
    from deep_financial.service import vector_store

    vector_store.reset()
    monkeypatch.setattr(vector_store, "MILVUS_PATH", tmp_path / "milvus.db")
    yield
    vector_store.reset()
