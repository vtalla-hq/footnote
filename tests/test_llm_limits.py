"""Groq client limits: rate-limit waits and the per-request deadline used by the demo."""
import time

import pytest
import requests

from footnote.llm import DeadlineExceeded, Groq, QuotaExhausted


class Resp:
    def __init__(self, status, headers=None, body=None, text=""):
        self.status_code, self.headers, self._body, self.text = status, headers or {}, body, text
        self.ok = status < 400

    def json(self):
        return self._body

    def raise_for_status(self):
        raise requests.HTTPError(str(self.status_code))


OK = Resp(200, body={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


class Session:
    def __init__(self, *responses):
        self.responses, self.timeouts = list(responses), []

    def post(self, url, headers, json, timeout):
        self.timeouts.append(timeout)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(tmp_path, session, **kw):
    c = Groq(cache_path=tmp_path / "c.sqlite", session=session, **kw)
    c._sleep = lambda s: None  # no real waiting in tests
    return c


def test_short_tpm_wait_is_waited_out(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    s = Session(Resp(429, {"retry-after": "3"}, text="rate limit (TPM)"), OK)
    assert client(tmp_path, s, max_wait_s=12)._call("m", [], {})["content"] == "hi"


def test_wait_past_deadline_raises_quota_so_caller_can_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    s = Session(Resp(429, {"retry-after": "8"}, text="rate limit (TPM)"))
    c = client(tmp_path, s, max_wait_s=12, deadline=time.monotonic() + 5)
    with pytest.raises(QuotaExhausted):
        c._call("m", [], {})


def test_repeated_429_raises_quota_not_runtime_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    s = Session(*[Resp(429, {"retry-after": "1"}, text="(TPM)")] * 3)
    with pytest.raises(QuotaExhausted):
        client(tmp_path, s, max_retries=2)._call("m", [], {})


def test_request_timeout_is_capped_by_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    s = Session(OK)
    client(tmp_path, s, request_timeout_s=40, deadline=time.monotonic() + 10)._call("m", [], {})
    assert s.timeouts[0] <= 10


def test_timeout_with_deadline_raises_deadline_exceeded(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    s = Session(requests.Timeout())
    with pytest.raises(DeadlineExceeded):
        client(tmp_path, s, deadline=time.monotonic() + 30)._call("m", [], {})


def test_expired_deadline_makes_no_call(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    s = Session(OK)
    with pytest.raises(DeadlineExceeded):
        client(tmp_path, s, deadline=time.monotonic() + 1)._call("m", [], {})
    assert s.timeouts == []
