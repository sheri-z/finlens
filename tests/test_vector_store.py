import numpy as np

from finlens.service import vector_store

SHA1 = "ab" * 20


def unit_vectors(n: int, dim: int = vector_store.DIMENSION, seed: int = 0) -> np.ndarray:
    vectors = np.random.default_rng(seed).normal(size=(n, dim)).astype("float32")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_the_nearest_chunk_to_a_stored_vector_is_itself(vector_db):
    vectors = unit_vectors(30)
    pages = [i // 3 + 1 for i in range(30)]
    vector_store.store_report(SHA1, vectors, pages)
    hits = vector_store.search(SHA1, vectors[7], k=5)
    assert hits[0].chunk_id == 7
    assert hits[0].page == pages[7]
    assert abs(hits[0].score - 1.0) < 1e-4
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_scores_match_a_plain_inner_product(vector_db):
    vectors = unit_vectors(40, seed=1)
    query = unit_vectors(1, seed=2)[0]
    vector_store.store_report(SHA1, vectors, [1] * 40)
    expected = np.argsort(-(vectors @ query))[:10]
    hits = vector_store.search(SHA1, query, k=10)
    assert [h.chunk_id for h in hits] == [int(i) for i in expected]
    assert np.allclose([h.score for h in hits], (vectors @ query)[expected], atol=1e-4)


def test_vectors_of_returns_the_stored_rows_in_the_order_asked(vector_db):
    vectors = unit_vectors(10, seed=3)
    vector_store.store_report(SHA1, vectors, [1] * 10)
    got = vector_store.vectors_of(SHA1, [4, 1, 9])
    assert np.allclose(got, vectors[[4, 1, 9]], atol=1e-6)


def test_storing_a_report_again_replaces_it(vector_db):
    vector_store.store_report(SHA1, unit_vectors(10), [1] * 10)
    assert vector_store.has_report(SHA1, chunks=10)
    vector_store.store_report(SHA1, unit_vectors(6, seed=5), [1] * 6)
    assert vector_store.has_report(SHA1, chunks=6)
    assert not vector_store.has_report(SHA1, chunks=10)
    assert vector_store.stored_reports() == [SHA1]


def test_a_report_that_is_not_stored(vector_db):
    assert not vector_store.has_report("cd" * 20)
    vector_store.drop_report("cd" * 20)  # nothing to drop, no error


def test_a_report_stored_by_an_earlier_process_can_be_searched(vector_db):
    vectors = unit_vectors(12, seed=4)
    vector_store.store_report(SHA1, vectors, [1] * 12)
    vector_store.reset()  # what a restart does: the collection is on disk, not loaded
    assert vector_store.search(SHA1, vectors[5], k=3)[0].chunk_id == 5
    assert np.allclose(vector_store.vectors_of(SHA1, [2]), vectors[[2]], atol=1e-6)


def test_threads_that_start_together_share_one_connection(vector_db):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        clients = list(pool.map(lambda _: vector_store.client(), range(8)))
    assert all(c is clients[0] for c in clients)


def test_warm_searches_for_real(vector_db):
    vector_store.store_report(SHA1, unit_vectors(5, seed=6), [1] * 5)
    assert vector_store.warm(SHA1) == 3


def test_a_search_stays_inside_one_report(vector_db):
    vectors = unit_vectors(10, seed=7)
    other = "cd" * 20
    vector_store.store_report(SHA1, vectors[:5], [1] * 5)
    vector_store.store_report(other, vectors[5:], [2] * 5)
    hits = vector_store.search(SHA1, vectors[7], k=10)  # closest to a chunk of the other report
    assert len(hits) == 5
    assert all(h.page == 1 for h in hits)
    assert vector_store.stored_reports() == sorted([SHA1, other])
    vector_store.drop_report(other)
    assert vector_store.stored_reports() == [SHA1]


def test_only_a_sha1_is_accepted_in_a_filter(vector_db):
    import pytest

    with pytest.raises(ValueError):
        vector_store.count('x" or sha1 != "')
