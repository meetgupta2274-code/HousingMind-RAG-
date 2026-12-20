from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

ALLOWED_ORIGIN = "http://allowed.example"


@pytest.fixture
def settings() -> Settings:
    # _env_file=None: tests never read the developer's backend/.env
    return Settings(
        _env_file=None,
        environment="test",
        log_json=True,
        cors_origins=[ALLOWED_ORIGIN],
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings, services_factory=None)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    # raise_server_exceptions=False: crashes must come back as our 500 envelope
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
