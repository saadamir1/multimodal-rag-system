from fastapi.testclient import TestClient

from mmrag.api import app


def test_home_serves_ask_ui():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "Multimodal RAG" in response.text
    assert "/ask" in response.text
