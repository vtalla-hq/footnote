"""The demo's question-answering service (used by the Vercel function and local dev).

Retrieval: dense bge-small top-10, restricted to the company named in the question
(`configs/dense_company_256.yaml`: recall@10 0.549 vs 0.393 for the eval's top-5 baseline). No
reranker: on CPU it costs 4-10 s/query even with small ONNX models. Generation: the eval's generator (gpt-oss-120b, same prompt and citation
validation); if a 120b call is rate-limited the request falls back to gpt-oss-20b and the
response says so.

Every request gets a time budget below the platform limit (Vercel kills the function at 60 s),
so a slow or rate-limited Groq turns into a clear "busy" error instead of a hung request.
"""
from __future__ import annotations

import time
from functools import lru_cache

from footnote.citations import extract_citations
from footnote.generate import generate
from footnote.llm import DeadlineExceeded, Groq, QuotaExhausted
from footnote.retrieve import Retriever

RETRIEVAL = {"method": "dense", "table": "chunks_256", "k": 10, "ef_search": 100, "prefilter": "company_year",
             "expand": "page_tables", "max_chunks": 12}  # = configs/demo_256.yaml
PRIMARY = "openai/gpt-oss-120b"
FALLBACK = "openai/gpt-oss-20b"
GEN_PARAMS = {"temperature": 0, "reasoning_effort": "medium", "include_reasoning": False, "max_tokens": 2048}
MAX_QUESTION_CHARS = 600
BUDGET_S = 50.0  # whole request, under Vercel's 60 s maxDuration
MAX_RATE_WAIT_S = 12.0  # wait out a per-minute (TPM) limit up to this long before falling back


class Busy(RuntimeError):
    """Both models are rate-limited or Groq is too slow right now; retry_after_s is a hint."""

    def __init__(self, msg: str, retry_after_s: float | None = None):
        super().__init__(msg)
        self.retry_after_s = retry_after_s


@lru_cache(maxsize=1)
def _retriever() -> Retriever:
    return Retriever(RETRIEVAL)


def _search(question: str):
    try:
        return _retriever().search(question)
    except Exception:
        _retriever.cache_clear()  # stale connection after a cold period: reconnect once
        return _retriever().search(question)


def answer(question: str) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("empty question")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"question longer than {MAX_QUESTION_CHARS} characters")
    t0 = time.perf_counter()
    deadline = time.monotonic() + BUDGET_S
    res = _search(question)
    t1 = time.perf_counter()
    # a client per request: the deadline is per request, and the answer cache is shared via sqlite
    client = Groq(max_retries=3, max_wait_s=MAX_RATE_WAIT_S, request_timeout_s=40, deadline=deadline)
    model, fallback_reason = PRIMARY, None
    try:
        try:
            g = generate(client, question, res.hits, PRIMARY, **GEN_PARAMS)
        except QuotaExhausted as e:
            model, fallback_reason = FALLBACK, f"{PRIMARY} rate-limited: {str(e)[:160]}"
            g = generate(client, question, res.hits, FALLBACK, **GEN_PARAMS)
    except QuotaExhausted as e:
        raise Busy("both models are at the free tier's rate limit", retry_after_s=e.retry_after) from e
    except DeadlineExceeded as e:
        raise Busy("the model took too long to answer") from e
    t2 = time.perf_counter()
    cited = set(extract_citations(g.answer))
    company = res.info.get("company_filter")
    return {
        "question": question,
        "answer": g.answer,
        "status": g.status,  # answered | refused | refused_invalid_citations
        "model": model,
        "fallback_reason": fallback_reason,
        "company": company,
        # when no covered company was recognised, list them so a refusal can say what *is* covered
        "companies": [] if company else _retriever().companies,
        "citations": [{"chunk_id": h.chunk_id, "doc_name": h.doc_name, "company": h.company,
                       "doc_type": h.doc_type, "fiscal_year": h.fiscal_year, "pages": h.pages}
                      for h in res.hits if h.chunk_id in cited],
        "chunks": [{"chunk_id": h.chunk_id, "doc_name": h.doc_name, "company": h.company,
                    "doc_type": h.doc_type, "fiscal_year": h.fiscal_year, "pages": h.pages,
                    "section": h.section, "chunk_type": h.chunk_type, "score": round(h.score, 4),
                    "text": h.text, "cited": h.chunk_id in cited} for h in res.hits],
        "attempts": g.attempts,
        "latency_ms": {"retrieval": round((t1 - t0) * 1e3), "generation": round((t2 - t1) * 1e3)},
    }
