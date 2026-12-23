import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.core.config import Settings
from app.core.errors import ServiceUnavailableError
from app.core.guards import QueryGate, RateLimitedError, RateLimiter, TokenBucket, client_ip
from app.main import create_app
from app.services.cache import AnswerCache, CachedAnswer, normalise_question
from tests.conftest import ALLOWED_ORIGIN

# ---------- token bucket / rate limiter ----------


def test_bucket_allows_burst_then_refills() -> None:
    bucket = TokenBucket(per_minute=60, burst=2)  # 1 token per second
    assert bucket.take("ip", now=0) == 0
    assert bucket.take("ip", now=0) == 0
    assert bucket.take("ip", now=0) == pytest.approx(1.0)  # empty: wait ~1 s
    assert bucket.take("ip", now=1.0) == 0  # refilled


def test_limiter_is_per_ip_and_reports_retry_after() -> None:
    limiter = RateLimiter(per_ip_per_minute=6, per_ip_burst=1, global_per_minute=1000)
    limiter.check("1.1.1.1", now=0)
    limiter.check("2.2.2.2", now=0)  # another client is not affected
    with pytest.raises(RateLimitedError) as caught:
        limiter.check("1.1.1.1", now=0)
    assert caught.value.retry_after_s == 10  # 6 per minute -> one every 10 s
    assert caught.value.headers == {"Retry-After": "10"}


def test_global_limit_caps_all_clients() -> None:
    limiter = RateLimiter(per_ip_per_minute=100, per_ip_burst=100, global_per_minute=6)
    limiter.check("a", now=0)  # global burst = 6 // 6 = 1
    with pytest.raises(RateLimitedError, match="very busy"):
        limiter.check("b", now=0)


def test_zero_disables_rate_limiting() -> None:
    limiter = RateLimiter(per_ip_per_minute=0, per_ip_burst=0, global_per_minute=0)
    for _ in range(100):
        limiter.check("ip", now=0)


def test_idle_buckets_are_pruned() -> None:
    bucket = TokenBucket(per_minute=60, burst=1)
    bucket.take("old", now=0)
    bucket.take("new", now=900)
    bucket.prune(now=1000, idle_s=600)
    assert len(bucket) == 1


# ---------- client ip behind proxies ----------


def _request(peer: str, forwarded: str | None) -> Request:
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


def test_client_ip_direct_ignores_forwarded_header() -> None:
    assert client_ip(_request("9.9.9.9", "1.2.3.4"), trusted_proxy_hops=0) == "9.9.9.9"


def test_client_ip_cannot_be_spoofed_behind_one_proxy() -> None:
    # the client sent "X-Forwarded-For: 6.6.6.6"; the proxy appended the real address
    request = _request("10.0.0.1", "6.6.6.6, 203.0.113.7")
    assert client_ip(request, trusted_proxy_hops=1) == "203.0.113.7"


def _viewer_request(viewer: str | None) -> Request:
    headers = [(b"x-forwarded-for", b"6.6.6.6, 198.51.100.9")]
    if viewer is not None:
        headers.append((b"cloudfront-viewer-address", viewer.encode()))
    return Request({"type": "http", "headers": headers, "client": ("10.0.0.1", 1234)})


@pytest.mark.parametrize(
    ("viewer", "expected"),
    [
        ("203.0.113.7:46532", "203.0.113.7"),
        ("2001:db8::1:46532", "2001:db8::1"),
        ("[2001:db8::1]:46532", "2001:db8::1"),
    ],
)
def test_client_ip_from_trusted_viewer_header(viewer: str, expected: str) -> None:
    request = _viewer_request(viewer)
    assert client_ip(request, 1, client_ip_header="CloudFront-Viewer-Address") == expected


@pytest.mark.parametrize("viewer", [None, "", "garbage", "1.2.3.4:", ":443"])
def test_client_ip_falls_back_when_viewer_header_missing_or_bad(viewer: str | None) -> None:
    request = _viewer_request(viewer)
    assert client_ip(request, 1, client_ip_header="CloudFront-Viewer-Address") == "198.51.100.9"


# ---------- concurrency gate ----------


async def test_gate_rejects_when_full() -> None:
    gate = QueryGate(max_concurrent=1, wait_s=0.05)
    await gate.acquire()
    with pytest.raises(ServiceUnavailableError, match="busy"):
        await gate.acquire()
    gate.release()
    async with gate.slot():
        pass


async def test_gate_waits_for_a_free_slot() -> None:
    gate = QueryGate(max_concurrent=1, wait_s=1)
    await gate.acquire()
    asyncio.get_running_loop().call_later(0.05, gate.release)
    await gate.acquire()  # succeeds once the first one is released
    gate.release()


# ---------- answer cache ----------


def _answer(text: str = "x") -> CachedAnswer:
    return CachedAnswer(filters=None, stats=None, sources=[], text=text, done={})


def test_question_normalisation() -> None:
    assert normalise_question("  What is the price of a 2 BHK in Chennai?? ") == normalise_question(
        "what is the price of a 2 bhk in chennai"
    )


def test_cache_hit_expiry_and_lru() -> None:
    cache = AnswerCache(max_entries=2, ttl_s=10, version="v1")
    cache.put("a", _answer("A"), now=0)
    cache.put("b", _answer("B"), now=0)
    assert cache.get("A?", now=1) is not None  # normalised; "a" is now most recent
    cache.put("c", _answer("C"), now=1)  # evicts "b", the least recently used
    assert cache.get("b", now=1) is None
    assert cache.get("a", now=11) is None  # expired
    assert (cache.hits, cache.misses) == (1, 2)


def test_cache_key_includes_data_version() -> None:
    old = AnswerCache(max_entries=10, ttl_s=10, version="v1")
    old.put("q", _answer(), now=0)
    assert old._key("q") != AnswerCache(10, 10, "v2")._key("q")


def test_disabled_cache_stores_nothing() -> None:
    cache = AnswerCache(max_entries=0, ttl_s=10, version="v1")
    cache.put("q", _answer(), now=0)
    assert cache.get("q", now=0) is None


# ---------- HTTP-level protection ----------


@pytest.fixture
def protected_app() -> FastAPI:
    settings = Settings(
        _env_file=None,
        environment="production",
        cors_origins=[ALLOWED_ORIGIN],
        max_body_bytes=200,
    )
    return create_app(settings, services_factory=None)


def test_security_headers(protected_app: FastAPI) -> None:
    with TestClient(protected_app) as client:
        response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Cache-Control"] == "no-store"
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["Strict-Transport-Security"].startswith("max-age=")


def test_docs_page_has_no_strict_csp(protected_app: FastAPI) -> None:
    with TestClient(protected_app) as client:
        response = client.get("/docs")
    assert response.status_code == 200
    assert "Content-Security-Policy" not in response.headers


def test_oversized_body_is_rejected(protected_app: FastAPI) -> None:
    with TestClient(protected_app) as client:
        response = client.post("/api/v1/query", json={"question": "x" * 400})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
