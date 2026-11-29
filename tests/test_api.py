"""The demo API maps service errors to clear HTTP responses (no hung or opaque 500s)."""
import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

import footnote.service as service

spec = importlib.util.spec_from_file_location("demo_api", Path(__file__).parent.parent / "web" / "api" / "index.py")
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
client = TestClient(api.app)


def test_busy_is_503_with_retry_after(monkeypatch):
    def busy(q):
        raise service.Busy("both models are at the free tier's rate limit", retry_after_s=23.4)

    monkeypatch.setattr(service, "answer", busy)
    r = client.post("/api/ask", json={"question": "x"})
    assert r.status_code == 503
    assert r.headers["retry-after"] == "23"
    assert "try again in about 23 s" in r.json()["detail"]


def test_bad_question_is_400(monkeypatch):
    def bad(q):
        raise ValueError("empty question")

    monkeypatch.setattr(service, "answer", bad)
    assert client.post("/api/ask", json={"question": ""}).status_code == 400
