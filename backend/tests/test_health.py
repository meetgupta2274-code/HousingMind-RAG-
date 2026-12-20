from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import __version__
from app.core.readiness import Readiness
from app.schemas.common import CheckResult


def test_health_get(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_head_for_uptime_monitors(client: TestClient) -> None:
    response = client.head("/health")
    assert response.status_code == 200
    assert response.content == b""


def test_ready_with_no_checks(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["version"] == __version__
    assert body["environment"] == "test"
    assert body["checks"] == {}


def test_ready_reports_failing_check_as_503(app: FastAPI, client: TestClient) -> None:
    async def ok() -> CheckResult:
        return CheckResult(ok=True)

    async def broken() -> CheckResult:
        raise ConnectionError("secret-host:6333 refused")

    readiness: Readiness = app.state.readiness
    readiness.register("good", ok)
    readiness.register("bad", broken)

    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["good"] == {"ok": True, "detail": None}
    # only the error type leaks, never the message (it may contain hosts or keys)
    assert body["checks"]["bad"] == {"ok": False, "detail": "ConnectionError"}
