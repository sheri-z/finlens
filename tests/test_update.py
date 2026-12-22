import csv
import os

import numpy as np
import pytest

from finlens.paths import is_fresh
from finlens.pipeline import update
from finlens.service import vector_store


def touch(path, mtime):
    path.write_text("x")
    os.utime(path, (mtime, mtime))
    return path


def test_is_fresh_needs_outputs_at_least_as_new_as_inputs(tmp_path):
    src = touch(tmp_path / "in", 100)
    assert is_fresh([touch(tmp_path / "out", 200)], [src])
    assert is_fresh([touch(tmp_path / "same", 100)], [src])
    assert not is_fresh([touch(tmp_path / "old", 50)], [src])


def test_is_fresh_is_false_when_an_output_is_missing(tmp_path):
    src = touch(tmp_path / "in", 100)
    new = touch(tmp_path / "new", 200)
    assert not is_fresh([new, tmp_path / "missing"], [src])


@pytest.fixture
def kb(tmp_path, monkeypatch, vector_db):
    """An empty knowledge base folder, with every path of update.py redirected to it."""
    dirs = {name: tmp_path / name for name in ("pdf", "parsed", "pages", "clean", "index")}
    for d in dirs.values():
        d.mkdir()
    monkeypatch.setattr(update, "PDF_DIR", dirs["pdf"])
    monkeypatch.setattr(update, "PARSED_DIR", dirs["parsed"])
    monkeypatch.setattr(update, "PAGES_DIR", dirs["pages"])
    monkeypatch.setattr(update, "CLEAN_DIR", dirs["clean"])
    monkeypatch.setattr(update, "INDEX_DIR", dirs["index"])
    monkeypatch.setattr(update, "SUBSET_PATH", tmp_path / "subset.csv")
    monkeypatch.setattr(update, "METADATA_PATH", tmp_path / "metadata.json")
    return dirs


def test_register_copies_the_pdf_and_adds_a_row(kb, tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF fake")
    sha1 = update.register(pdf, "Acme Corp.", "USD", "Technology")
    assert (kb["pdf"] / f"{sha1}.pdf").read_bytes() == b"%PDF fake"
    rows = list(csv.DictReader(open(tmp_path / "subset.csv")))
    assert rows == [
        {"sha1": sha1, "cur": "USD", "company_name": "Acme Corp.", "major_industry": "Technology"}
    ]


def test_register_twice_does_not_duplicate_the_row(kb, tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"same bytes")
    update.register(pdf, "Acme Corp.", "USD", "Technology")
    update.register(pdf, "Acme Corp.", "USD", "Technology")
    assert len(update.read_subset()[1]) == 1


def test_unregister_deletes_files_and_the_row(kb, tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"to be removed")
    sha1 = update.register(pdf, "Acme Corp.", "USD", "Technology")
    (kb["clean"] / f"{sha1}.json").write_text("{}")
    (kb["index"] / f"{sha1}.chunks.json").write_text("[]")
    vectors = np.eye(4, vector_store.DIMENSION, dtype="float32")
    vector_store.store_report(sha1, vectors, [1, 1, 2, 2])
    deleted = update.unregister(sha1)
    assert set(deleted) == {
        f"{sha1}.pdf",
        f"{sha1}.json",
        f"{sha1}.chunks.json",
        f"{sha1}: vectors in the vector database",
    }
    assert not vector_store.has_report(sha1)
    assert update.read_subset()[1] == []
    assert not list(kb["pdf"].iterdir())


def test_find_sha1_needs_exactly_one_match(kb, tmp_path):
    for content, name in ((b"one", "A Corp."), (b"two", "B Corp.")):
        pdf = tmp_path / "r.pdf"
        pdf.write_bytes(content)
        update.register(pdf, name, "USD", "Technology")
    first = update.read_subset()[1][0]["sha1"]
    assert update.find_sha1(first[:10]) == first
    with pytest.raises(update.ReportNotFound):
        update.find_sha1("zzzz")


def test_unregister_takes_the_report_out_of_the_routing_list(kb, tmp_path):
    import json

    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"routed report")
    sha1 = update.register(pdf, "Acme Corp.", "USD", "Technology")
    other = {"sha1": "ee" * 20, "routing_names": ["Other"]}
    (tmp_path / "metadata.json").write_text(
        json.dumps([{"sha1": sha1, "routing_names": ["Acme"]}, other])
    )
    deleted = update.unregister(sha1)
    assert f"{sha1}: entry in metadata.json" in deleted
    assert json.loads((tmp_path / "metadata.json").read_text()) == [other]
