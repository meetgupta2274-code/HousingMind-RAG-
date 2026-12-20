import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingest.indexer import index_listings
from app.main import create_app
from app.providers.llm import LLMRateLimitedError
from app.providers.vectorstore import QdrantListingStore, make_client
from app.services.container import Services, compose
from app.services.stats import StatsService
from tests.conftest import ALLOWED_ORIGIN
from tests.ingest_fixtures import FakeEmbedder
from tests.pipeline_fixtures import FakeLLM, build_sample_db, llm_plan, sample_listings


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return build_sample_db(tmp_path / "api.sqlite")


def make_client_for(
    db_path: Path, llm: FakeLLM | None, cache_size: int = 0, **overrides: Any
) -> TestClient:
    settings = Settings(
        _env_file=None,
        environment="test",
        cors_origins=[ALLOWED_ORIGIN],
        retrieval_top_k=3,
        **overrides,
    )

    async def factory(_: Settings) -> Services:
        stats = StatsService(db_path)
        catalog = stats.load_catalog()
        store = QdrantListingStore(make_client(":memory:", None), "housing_listings")
        embedder = FakeEmbedder()
        await index_listings(
            sample_listings(), store=store, embedder=embedder, dataset_version="testv1"
        )
        return compose(
            catalog, stats, store, embedder, llm, top_k=3, cache_size=cache_size, cache_ttl_s=60
        )

    return TestClient(create_app(settings, services_factory=factory), raise_server_exceptions=False)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(db_path: Path, llm: FakeLLM) -> Iterator[TestClient]:
    with make_client_for(db_path, llm) as test_client:
        yield test_client


def sse_events(text: str) -> list[tuple[str, Any]]:
    events = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        name = data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = line.split(":", 1)[1].strip()
        if name and data is not None:
            events.append((name, json.loads(data)))
    return events


# ---------- readiness and meta ----------


def test_ready_checks_all_dependencies(client: TestClient) -> None:
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert set(body["checks"]) == {"stats_db", "vector_store", "data_version", "llm"}


def test_meta(client: TestClient) -> None:
    body = client.get("/api/v1/meta").json()
    assert body["listings"] == 13
    assert {c["name"] for c in body["cities"]} == {"Mumbai", "Kolkata", "Delhi", "Bangalore"}
    assert body["data_year"] == 2020
    assert len(body["amenities"]) == 35


# ---------- /query ----------


def test_query_statistics(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(intent="statistics", cities=["Mumbai"], bedrooms={"min": 3, "max": 3})
    response = client.post("/api/v1/query", json={"question": "avg price 3 bhk Mumbai"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The answer is here."
    assert body["stats"]["overall"]["count"] == 3
    assert body["sources"] == []  # statistics only: no example listings
    assert body["filters"]["parser"] == "llm"
    assert body["usage"]["prompt_tokens"] == 600  # parser 100 + answer 500
    assert body["request_id"] == response.headers["X-Request-ID"]

    # the answer model got exact statistics, not raw listings
    prompt = llm.stream_calls[0][1].content
    assert "count 3; average (mean) price Rs 3 crore" in prompt
    assert "<listings>\nnone found\n</listings>" in prompt


def test_query_listings_are_filtered_and_cited(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(intent="listings", localities=["Salt Lake"], resale=True)
    body = client.post("/api/v1/query", json={"question": "resale in salt lake"}).json()
    assert {s["locality"] for s in body["sources"]} == {"Salt Lake City"}
    assert all(s["resale"] for s in body["sources"])
    assert [s["ref"] for s in body["sources"]] == [1, 2]
    assert "[1] 2 BHK resale, Salt Lake City, Kolkata" in llm.stream_calls[0][1].content


def test_cheapest_uses_ordered_lookup(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(intent="listings", cities=["Mumbai"], sort_by="price_low")
    body = client.post("/api/v1/query", json={"question": "cheapest in Mumbai"}).json()
    prices = [s["price_inr"] for s in body["sources"]]
    assert prices == sorted(prices)
    assert prices[0] == 15_000_000


def test_amenity_unknown_everywhere_is_relaxed(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(intent="both", localities=["Powai"], amenities=["swimming_pool"])
    body = client.post("/api/v1/query", json={"question": "Powai with pool"}).json()
    assert body["filters"]["relaxed_amenities"] == ["swimming_pool"]
    assert body["filters"]["amenities"] == []
    assert body["stats"]["overall"]["count"] == 4
    assert "DROPPED amenity filter: swimming pool" in llm.stream_calls[0][1].content


def test_amenity_known_somewhere_is_kept(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(intent="statistics", cities=["Mumbai"], amenities=["gym"])
    body = client.post("/api/v1/query", json={"question": "Mumbai with gym"}).json()
    assert body["filters"]["relaxed_amenities"] == []
    assert body["stats"]["overall"]["count"] == 1


def test_out_of_scope_never_calls_answer_model(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(intent="out_of_scope", unsupported_places=["Pune"])
    body = client.post("/api/v1/query", json={"question": "2 bhk in Pune"}).json()
    assert "Pune is not in the data" in body["answer"]
    assert llm.stream_calls == []


def test_rate_limit_maps_to_429(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(cities=["Mumbai"])
    llm.fail_stream = LLMRateLimitedError("busy")
    response = client.post("/api/v1/query", json={"question": "flats in Mumbai"})
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "llm_rate_limited"


@pytest.mark.parametrize("question", ["", "hi", "x" * 501])
def test_question_length_is_validated(client: TestClient, question: str) -> None:
    response = client.post("/api/v1/query", json={"question": question})
    assert response.status_code == 422


# ---------- /query/stream ----------


def test_stream_event_order(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(intent="both", cities=["Kolkata"])
    response = client.post("/api/v1/query/stream", json={"question": "homes in Kolkata"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response.text)
    names = [name for name, _ in events]
    assert names == ["filters", "stats", "sources", "token", "token", "done"]
    assert "".join(d["text"] for n, d in events if n == "token") == "The answer is here."
    done = events[-1][1]
    assert done["request_id"] == response.headers["X-Request-ID"]
    assert done["timings"]["total_ms"] > 0


def test_stream_reports_errors_as_event(client: TestClient, llm: FakeLLM) -> None:
    llm.plan = llm_plan(cities=["Mumbai"])
    llm.fail_stream = LLMRateLimitedError("busy")
    events = sse_events(client.post("/api/v1/query/stream", json={"question": "Mumbai"}).text)
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "llm_rate_limited"


# ---------- degraded modes ----------


def test_without_llm_key_queries_return_503_but_meta_works(db_path: Path) -> None:
    with make_client_for(db_path, llm=None) as client:
        assert client.get("/api/v1/meta").status_code == 200
        response = client.post("/api/v1/query", json={"question": "3 bhk in Mumbai"})
        assert response.status_code == 503
        assert client.get("/ready").json()["checks"]["llm"]["ok"] is False


def test_startup_failure_keeps_health_up(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, environment="test", cors_origins=[ALLOWED_ORIGIN])

    async def broken(_: Settings) -> Services:
        raise FileNotFoundError("stats database not found")

    with TestClient(create_app(settings, services_factory=broken)) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert "stats database not found" in ready.json()["checks"]["services"]["detail"]
        assert client.post("/api/v1/query", json={"question": "3 bhk"}).status_code == 503


# ---------- cache and rate limits through the API ----------


def test_repeated_question_is_served_from_cache(db_path: Path) -> None:
    llm = FakeLLM(plan=llm_plan(intent="statistics", cities=["Mumbai"]))
    with make_client_for(db_path, llm, cache_size=10) as client:
        first = client.post("/api/v1/query", json={"question": "Prices in Mumbai?"}).json()
        second = client.post("/api/v1/query", json={"question": "prices in mumbai"}).json()
        events = sse_events(
            client.post("/api/v1/query/stream", json={"question": "PRICES IN MUMBAI"}).text
        )
    assert len(llm.json_calls) == 1  # parsed once
    assert len(llm.stream_calls) == 1  # answered once
    assert second["answer"] == first["answer"]
    assert second["stats"] == first["stats"]
    assert second["usage"] == {"prompt_tokens": 0, "completion_tokens": 0}
    assert events[-1][0] == "done"
    assert events[-1][1]["cached"] is True


def test_failed_answers_are_not_cached(db_path: Path) -> None:
    llm = FakeLLM(plan=llm_plan(cities=["Mumbai"]), fail_stream=LLMRateLimitedError("busy"))
    with make_client_for(db_path, llm, cache_size=10) as client:
        assert client.post("/api/v1/query", json={"question": "Mumbai"}).status_code == 429
        llm.fail_stream = None
        assert client.post("/api/v1/query", json={"question": "Mumbai"}).status_code == 200
    assert len(llm.stream_calls) == 2


def test_rate_limit_returns_429_with_retry_after(db_path: Path) -> None:
    llm = FakeLLM(plan=llm_plan(cities=["Mumbai"]))
    with make_client_for(db_path, llm, rate_limit_per_minute=6, rate_limit_burst=2) as client:
        codes = [
            client.post("/api/v1/query", json={"question": f"Mumbai {i}"}).status_code
            for i in range(3)
        ]
        limited = client.post("/api/v1/query/stream", json={"question": "Mumbai again"})
        meta = client.get("/api/v1/meta")
    assert codes == [200, 200, 429]
    assert limited.status_code == 429  # plain JSON error, before any stream starts
    assert limited.headers["Retry-After"] == "10"
    assert limited.json()["error"]["code"] == "rate_limited"
    assert meta.status_code == 200  # only question endpoints are limited
