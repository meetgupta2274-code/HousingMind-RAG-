"""Readiness checks: is every dependency (vector store, stats DB, ...) reachable?

Services register a check at startup; GET /ready runs them all in parallel, each with a timeout.
Liveness (/health) never calls these, so a slow dependency does not get the process restarted.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from app.schemas.common import CheckResult

logger = logging.getLogger(__name__)

ReadinessCheck = Callable[[], Awaitable[CheckResult]]


class Readiness:
    def __init__(self, timeout_s: float = 3.0) -> None:
        self._checks: dict[str, ReadinessCheck] = {}
        self._timeout_s = timeout_s

    def register(self, name: str, check: ReadinessCheck) -> None:
        if name in self._checks:
            raise ValueError(f"readiness check '{name}' is already registered")
        self._checks[name] = check

    async def _run_one(self, name: str, check: ReadinessCheck) -> CheckResult:
        try:
            return await asyncio.wait_for(check(), timeout=self._timeout_s)
        except TimeoutError:
            return CheckResult(ok=False, detail=f"timed out after {self._timeout_s}s")
        except Exception as exc:
            logger.warning("readiness check failed", extra={"check": name}, exc_info=exc)
            # Only the error type goes out; the message may hold internal details.
            return CheckResult(ok=False, detail=type(exc).__name__)

    async def run(self) -> dict[str, CheckResult]:
        names = list(self._checks)
        results = await asyncio.gather(*(self._run_one(n, self._checks[n]) for n in names))
        return dict(zip(names, results, strict=True))
