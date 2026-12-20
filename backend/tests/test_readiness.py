import asyncio

import pytest

from app.core.readiness import Readiness
from app.schemas.common import CheckResult


async def test_slow_check_times_out() -> None:
    async def slow() -> CheckResult:
        await asyncio.sleep(5)
        return CheckResult(ok=True)

    readiness = Readiness(timeout_s=0.05)
    readiness.register("slow", slow)
    result = await readiness.run()
    assert result["slow"].ok is False
    assert result["slow"].detail is not None
    assert "timed out" in result["slow"].detail


def test_duplicate_check_name_is_rejected() -> None:
    async def ok() -> CheckResult:
        return CheckResult(ok=True)

    readiness = Readiness()
    readiness.register("db", ok)
    with pytest.raises(ValueError, match="already registered"):
        readiness.register("db", ok)
