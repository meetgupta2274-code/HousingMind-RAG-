"""Abuse and overload protection for the question endpoints.

- RateLimiter: token buckets per client IP and one global bucket (protects the LLM quota)
- QueryGate:   at most N questions in flight; others wait briefly, then get 503
- client_ip:   the real client address behind a known number of proxies

Everything is in-process memory: correct for the single-instance deployments this project
targets (Render web service, one Lambda container per request). With several instances behind
a load balancer, the limits apply per instance; move the buckets to Redis if that matters.
"""

import asyncio
import math
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import Request

from app.core.errors import AppError, ServiceUnavailableError


class RateLimitedError(AppError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(message, details={"retry_after_s": retry_after_s})
        self.retry_after_s = retry_after_s
        self.headers = {"Retry-After": str(retry_after_s)}


def _address_from_viewer_header(value: str) -> str | None:
    """'203.0.113.7:46532' or '2001:db8::1:46532' (IP, then ':port') -> the IP."""
    address, sep, port = value.strip().rpartition(":")
    if not sep or not port.isdigit() or not address:
        return None
    return address.strip("[]")


def client_ip(
    request: Request, trusted_proxy_hops: int, client_ip_header: str | None = None
) -> str:
    """The real client address.

    - `client_ip_header`: a header that only a trusted proxy can set, holding 'ip:port'
      (CloudFront's CloudFront-Viewer-Address). Used when present and well-formed.
    - Else, with N trusted proxies in front, the N-th address from the right of
      X-Forwarded-For (addresses further left were written by the client and can be faked).
    - Else the TCP peer.
    """
    if client_ip_header:
        address = _address_from_viewer_header(request.headers.get(client_ip_header, ""))
        if address:
            return address
    if trusted_proxy_hops > 0:
        forwarded = request.headers.get("x-forwarded-for", "")
        hops = [part.strip() for part in forwarded.split(",") if part.strip()]
        if len(hops) >= trusted_proxy_hops:
            return hops[-trusted_proxy_hops]
    return request.client.host if request.client else "unknown"


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated: float


class TokenBucket:
    def __init__(self, per_minute: int, burst: int) -> None:
        self.rate = per_minute / 60.0
        self.capacity = float(max(burst, 1))
        self._buckets: dict[str, _Bucket] = {}

    def take(self, key: str, now: float) -> float:
        """Take one token. Returns 0 if allowed, else the seconds until a token is free."""
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = _Bucket(self.capacity, now)
        bucket.tokens = min(self.capacity, bucket.tokens + (now - bucket.updated) * self.rate)
        bucket.updated = now
        if bucket.tokens >= 1:
            bucket.tokens -= 1
            return 0.0
        return (1 - bucket.tokens) / self.rate if self.rate else math.inf

    def prune(self, now: float, idle_s: float = 600) -> None:
        for key in [k for k, b in self._buckets.items() if now - b.updated > idle_s]:
            del self._buckets[key]

    def __len__(self) -> int:
        return len(self._buckets)


class RateLimiter:
    def __init__(self, per_ip_per_minute: int, per_ip_burst: int, global_per_minute: int) -> None:
        self.enabled = per_ip_per_minute > 0
        self.per_ip = TokenBucket(per_ip_per_minute, per_ip_burst)
        self.overall = TokenBucket(global_per_minute, max(global_per_minute // 6, 1))

    def check(self, ip: str, now: float | None = None) -> None:
        if not self.enabled:
            return
        now = time.monotonic() if now is None else now
        if len(self.per_ip) > 10_000:
            self.per_ip.prune(now)
        wait = self.per_ip.take(ip, now)
        if wait:
            raise RateLimitedError(
                "Too many questions. Please wait a moment.", retry_after_s=math.ceil(wait)
            )
        wait = self.overall.take("*", now)
        if wait:
            raise RateLimitedError(
                "The service is very busy. Please try again shortly.",
                retry_after_s=math.ceil(wait),
            )


class QueryGate:
    """Caps parallel questions: each one holds an LLM call and some memory."""

    def __init__(self, max_concurrent: int, wait_s: float) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._wait_s = wait_s

    async def acquire(self) -> None:
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._wait_s)
        except TimeoutError:
            raise ServiceUnavailableError(
                "The service is busy answering other questions. Please try again."
            ) from None

    def release(self) -> None:
        self._semaphore.release()

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            self.release()
