from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, cast

import pytest

from app.core.ssm import SSM_PATH_ENV, fetch_parameters, load_ssm_into_environ

if TYPE_CHECKING:
    from mypy_boto3_ssm import SSMClient


class _FakePaginator:
    def __init__(self, pages: list[dict[str, Any]], calls: list[dict[str, Any]]) -> None:
        self._pages = pages
        self._calls = calls

    def paginate(self, **kwargs: Any) -> Iterator[dict[str, Any]]:
        self._calls.append(kwargs)
        yield from self._pages


class _FakeSsm:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self.pages = pages
        self.calls: list[dict[str, Any]] = []

    def get_paginator(self, name: str) -> _FakePaginator:
        assert name == "get_parameters_by_path"
        return _FakePaginator(self.pages, self.calls)


def _client(pages: list[dict[str, Any]]) -> tuple["SSMClient", _FakeSsm]:
    fake = _FakeSsm(pages)
    return cast("SSMClient", fake), fake


PAGES = [
    {"Parameters": [{"Name": "/housingmind/prod/GROQ_API_KEY", "Value": "g-secret"}]},
    {"Parameters": [{"Name": "/housingmind/prod/weaviate_api_key", "Value": "w-secret"}]},
]


def test_fetch_reads_all_pages_decrypted_and_uses_last_segment() -> None:
    client, fake = _client(PAGES)
    assert fetch_parameters("/housingmind/prod/", client) == {
        "GROQ_API_KEY": "g-secret",
        "WEAVIATE_API_KEY": "w-secret",
    }
    assert fake.calls == [
        {"Path": "/housingmind/prod/", "WithDecryption": True, "Recursive": False}
    ]


def test_load_does_nothing_without_the_path_setting() -> None:
    client, fake = _client(PAGES)
    env: dict[str, str] = {}
    assert load_ssm_into_environ(env, client) == []
    assert env == {}
    assert fake.calls == []


def test_load_fills_missing_names_and_keeps_existing_values() -> None:
    client, fake = _client(PAGES)
    env = {SSM_PATH_ENV: "/housingmind/prod", "WEAVIATE_API_KEY": "explicit"}
    assert load_ssm_into_environ(env, client) == ["GROQ_API_KEY"]
    assert env["GROQ_API_KEY"] == "g-secret"
    assert env["WEAVIATE_API_KEY"] == "explicit"  # explicit environment wins
    assert fake.calls[0]["Path"] == "/housingmind/prod/"  # trailing slash added


@pytest.mark.parametrize("path", ["", "   "])
def test_blank_path_is_ignored(path: str) -> None:
    client, fake = _client(PAGES)
    assert load_ssm_into_environ({SSM_PATH_ENV: path}, client) == []
    assert fake.calls == []
