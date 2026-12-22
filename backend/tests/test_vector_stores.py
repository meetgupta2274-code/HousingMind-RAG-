from collections.abc import AsyncIterator

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.ingest.indexer import index_listings
from app.providers.vector_factory import make_vector_store
from app.providers.vectorstore import QdrantListingStore, make_client, versioned_name
from app.providers.weaviate_store import (
    normalise_url,
    version_from_description,
    weaviate_filter,
)
from app.schemas.query import NumRange, QueryFilters, ResolvedLocality
from tests.ingest_fixtures import FakeEmbedder
from tests.pipeline_fixtures import sample_listings


def leaves(built: object) -> list[tuple[str, str, object]]:
    """Flatten a Weaviate filter into (property, operator, value) conditions."""
    children = getattr(built, "filters", None)
    if children is not None:
        return [leaf for child in children for leaf in leaves(child)]
    operator = getattr(built, "operator")  # noqa: B009
    return [(str(getattr(built, "target")), operator.value, getattr(built, "value"))]  # noqa: B009


def kind(built: object) -> str:
    return type(built).__name__


POWAI = ResolvedLocality(city="Mumbai", locality="Powai", locality_key="powai")
SAKET = ResolvedLocality(city="Delhi", locality="Saket", locality_key="saket")


# ---------- Weaviate filter builder ----------


def test_no_filters_means_none() -> None:
    assert weaviate_filter(QueryFilters(), []) is None


def test_single_condition_is_not_wrapped() -> None:
    built = weaviate_filter(QueryFilters(cities=["Mumbai"]), [])
    assert kind(built) == "_FilterValue"
    assert leaves(built) == [("city", "ContainsAny", ["Mumbai"])]


def test_all_filters_are_combined() -> None:
    built = weaviate_filter(
        QueryFilters(
            cities=["Mumbai"],
            bedrooms=NumRange(min=2, max=3),
            price_inr=NumRange(max=10_000_000),
            resale=True,
            amenities=["gym", "lift"],
        ),
        [POWAI, SAKET],
    )
    assert kind(built) == "_FilterAnd"
    conditions = leaves(built)
    assert ("city", "ContainsAny", ["Mumbai"]) in conditions
    assert ("bedrooms", "GreaterThanEqual", 2) in conditions
    assert ("bedrooms", "LessThanEqual", 3) in conditions
    assert ("price_inr", "LessThanEqual", 10_000_000) in conditions
    assert ("resale", "Equal", True) in conditions
    assert ("amenities", "ContainsAll", ["gym", "lift"]) in conditions
    # each locality is matched together with its own city
    assert ("locality_key", "Equal", "powai") in conditions
    assert ("locality_key", "Equal", "saket") in conditions
    assert not [c for c in conditions if c[0] == "area_sqft"]  # unset ranges add nothing


def test_one_locality_needs_no_or() -> None:
    built = weaviate_filter(QueryFilters(), [POWAI])
    assert kind(built) == "_FilterAnd"  # city AND locality_key, no OR around it
    assert leaves(built) == [("city", "Equal", "Mumbai"), ("locality_key", "Equal", "powai")]


def test_two_localities_are_or_ed() -> None:
    built = weaviate_filter(QueryFilters(), [POWAI, SAKET])
    assert kind(built) == "_FilterOr"


# ---------- helpers ----------


@pytest.mark.parametrize(
    ("description", "version"),
    [
        (
            "HousingMind listings. version=housing_listings__abc__fd8204 dim=384",
            "housing_listings__abc__fd8204",
        ),
        ("version=x__pilot", "x__pilot"),
        ("no version here", None),
        (None, None),
    ],
)
def test_version_from_description(description: str | None, version: str | None) -> None:
    assert version_from_description(description) == version


def test_url_gets_https() -> None:
    assert normalise_url("abc.c0.eu-central-1.aws.weaviate.cloud").startswith("https://")
    assert normalise_url("http://localhost:8080") == "http://localhost:8080"


# ---------- settings and factory ----------


def test_unknown_vector_store_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, vector_store="pinecone")


def test_hybrid_alpha_must_be_between_0_and_1() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, hybrid_alpha=1.5)


async def test_weaviate_without_credentials_fails_clearly() -> None:
    settings = Settings(_env_file=None, vector_store="weaviate")
    with pytest.raises(RuntimeError, match="WEAVIATE_URL and WEAVIATE_API_KEY"):
        await make_vector_store(settings)


async def test_factory_builds_qdrant_store() -> None:
    store = await make_vector_store(Settings(_env_file=None, qdrant_url=":memory:"))
    assert store.kind == "qdrant"
    assert store.namespace == "housing_listings"
    await store.close()


def test_old_qdrant_alias_setting_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_ALIAS", "legacy_name")
    assert Settings(_env_file=None).index_namespace == "legacy_name"


# ---------- reusing vectors from another store ----------


@pytest.fixture
async def qdrant_store() -> AsyncIterator[QdrantListingStore]:
    store = QdrantListingStore(make_client(":memory:", None), "listings_test")
    yield store
    await store.close()


async def test_reused_vectors_skip_embedding(qdrant_store: QdrantListingStore) -> None:
    listings = sample_listings()
    embedder = FakeEmbedder()
    await index_listings(listings, store=qdrant_store, embedder=embedder, dataset_version="v1")
    vectors = await qdrant_store.all_vectors()
    assert len(vectors) == len(listings)

    target = QdrantListingStore(make_client(":memory:", None), "listings_test")
    calls_before = embedder.calls
    result = await index_listings(
        listings, store=target, embedder=embedder, dataset_version="v1", vectors=vectors
    )
    assert embedder.calls == calls_before  # nothing embedded again
    assert result.reused_vectors == len(listings)
    assert result.version == versioned_name("listings_test", "v1", embedder.model_name)
    await target.close()


async def test_partial_vectors_embed_only_the_missing(qdrant_store: QdrantListingStore) -> None:
    listings = sample_listings()
    embedder = FakeEmbedder()
    some = {listings[0].listing_id: [0.5] * embedder.dimension}
    result = await index_listings(
        listings, store=qdrant_store, embedder=embedder, dataset_version="v1", vectors=some
    )
    assert result.reused_vectors == 1
    assert result.points == len(listings)


async def test_wrong_size_vector_is_refused(qdrant_store: QdrantListingStore) -> None:
    listings = sample_listings()
    bad = {listings[0].listing_id: [0.1, 0.2]}
    with pytest.raises(RuntimeError, match="dims"):
        await index_listings(
            listings, store=qdrant_store, embedder=FakeEmbedder(), dataset_version="v1", vectors=bad
        )
