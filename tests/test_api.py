from fastapi.testclient import TestClient

import app


class FakeCollection:
    def get(self, include):
        return {"documents": ["A documented policy answer."]}

    def query(self, **kwargs):
        return {
            "documents": [["A documented policy answer."]],
            "metadatas": [[{"source": "policy.txt"}]],
            "distances": [[0.1]],
        }


def test_ask_rejects_invalid_top_k():
    client = TestClient(app.api)
    response = client.post("/ask", json={"question": "test", "top_k": 0})
    assert response.status_code == 422


def test_ask_reports_missing_key_without_exposing_secrets(monkeypatch):
    monkeypatch.setattr(app, "get_collection", lambda: FakeCollection())
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = TestClient(app.api).post("/ask", json={"question": "policy?"})
    assert response.status_code == 503
    assert "GROQ_API_KEY is missing" in response.json()["detail"]
    assert "test-key" not in response.text
