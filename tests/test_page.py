from fastapi.testclient import TestClient

from finlens.main import app


def test_the_page_is_served_without_a_key():
    # No `with`: the lifespan (knowledge base loading) is not needed to serve a static file.
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>FinLens</title>" in response.text
