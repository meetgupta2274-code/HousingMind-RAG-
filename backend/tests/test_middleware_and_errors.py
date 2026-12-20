import json
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.core.errors import ServiceUnavailableError
from app.core.logging import JsonFormatter, RequestIdFilter
from tests.conftest import ALLOWED_ORIGIN


class Echo(BaseModel):
    text: str


def _add_test_routes(app: FastAPI) -> None:
    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("internal secret detail")

    @app.get("/unavailable")
    async def unavailable() -> None:
        raise ServiceUnavailableError("Vector store is down.")

    @app.post("/echo")
    async def echo(body: Echo) -> Echo:
        return body


# ---------- request id ----------


def test_request_id_is_generated(client: TestClient) -> None:
    response = client.get("/health")
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 32


def test_safe_incoming_request_id_is_kept(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "trace-1234_abc"})
    assert response.headers["X-Request-ID"] == "trace-1234_abc"


@pytest.mark.parametrize("bad", ["short", "has spaces in it", "x" * 65, "<script>alert</script>"])
def test_unsafe_incoming_request_id_is_replaced(client: TestClient, bad: str) -> None:
    response = client.get("/health", headers={"X-Request-ID": bad})
    assert response.headers["X-Request-ID"] != bad


# ---------- error envelope ----------


def test_404_uses_error_envelope(client: TestClient) -> None:
    response = client.get("/nope")
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_unhandled_error_hides_details(app: FastAPI, client: TestClient) -> None:
    _add_test_routes(app)
    response = client.get("/boom")
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert "secret" not in response.text


def test_app_error_keeps_its_status_and_code(app: FastAPI, client: TestClient) -> None:
    _add_test_routes(app)
    response = client.get("/unavailable")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


def test_validation_error_lists_fields(app: FastAPI, client: TestClient) -> None:
    _add_test_routes(app)
    response = client.post("/echo", json={})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"][0]["field"] == "body.text"


# ---------- CORS ----------


def test_cors_allows_listed_origin(client: TestClient) -> None:
    response = client.options(
        "/health",
        headers={"Origin": ALLOWED_ORIGIN, "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


def test_cors_blocks_other_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in response.headers


# ---------- logging ----------


def test_json_log_line_has_request_id_and_extras() -> None:
    record = logging.makeLogRecord(
        {"name": "t", "levelname": "INFO", "msg": "hello %s", "args": ("x",), "status": 200}
    )
    RequestIdFilter().filter(record)
    line = json.loads(JsonFormatter().format(record))
    assert line["msg"] == "hello x"
    assert line["status"] == 200
    assert line["request_id"] == "-"
