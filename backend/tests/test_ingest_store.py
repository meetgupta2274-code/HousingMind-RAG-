import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.domain.listing import Listing
from app.ingest.clean import clean
from app.ingest.documents import format_inr, listing_payload, listing_text
from app.ingest.indexer import index_listings, point_id
from app.ingest.stats_db import build_stats_db, read_listings, read_meta
from app.providers.vectorstore import QdrantListingStore, make_client
from tests.ingest_fixtures import FakeEmbedder, raw


def _listings() -> list[Listing]:
    listings, _ = clean(
        [
            raw(locality="Andheri", amenities={"gym": True, "lift": False}),
            raw(locality="Powai", price=25_000_000, area=1500, bedrooms=3, resale=True),
            raw(city="Kolkata", locality="Salt Lake", price=4_500_000, area=900),
        ]
    )
    return listings


# ---------- documents ----------


@pytest.mark.parametrize(
    ("amount", "text"),
    [
        (4_500_000, "Rs 45 lakh"),
        (6_711_000, "Rs 67.1 lakh"),
        (10_000_000, "Rs 1 crore"),
        (12_500_000, "Rs 1.25 crore"),
    ],
)
def test_format_inr(amount: int, text: str) -> None:
    assert format_inr(amount) == text


def test_listing_text_mentions_only_present_amenities() -> None:
    andheri = next(x for x in _listings() if x.locality == "Andheri")
    text = listing_text(andheri)
    assert text.startswith("2 BHK new home in Andheri, Mumbai.")
    assert "Rs 10,000 per sq ft" in text
    assert "gym" in text
    assert "lift" not in text  # lift is False -> not a selling point


def test_payload_has_filter_fields() -> None:
    payload = listing_payload(_listings()[0])
    for key in (
        "city",
        "locality_key",
        "bedrooms",
        "price_inr",
        "area_sqft",
        "resale",
        "amenities",
    ):
        assert key in payload


# ---------- SQLite stats DB ----------


def test_stats_db_round_trip(tmp_path: Path) -> None:
    listings, report = clean([raw(locality="Andheri", amenities={"gym": True}), raw(locality="X")])
    path = tmp_path / "out" / "db.sqlite"
    build_stats_db(
        listings, path, dataset="t", dataset_version="v1", source_fingerprint="f", report=report
    )

    assert read_listings(path) == sorted(listings, key=lambda x: x.listing_id)
    meta = read_meta(path)
    assert meta["dataset_version"] == "v1"
    assert meta["row_count"] == "2"
    assert json.loads(meta["cleaning_report"])["output_rows"] == 2
    assert not path.with_name("db.sqlite.tmp").exists()

    with sqlite3.connect(path) as connection:
        gym, swimming_pool = connection.execute(
            "SELECT gym, swimming_pool FROM listings WHERE locality = 'Andheri'"
        ).fetchone()
    assert (gym, swimming_pool) == (1, None)  # stated yes / unknown


def test_read_only_open_never_creates_a_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.sqlite"
    with pytest.raises(FileNotFoundError, match="run the ingest"):
        read_meta(missing)
    assert not missing.exists()


# ---------- Qdrant indexing (in-memory Qdrant, fake embedder) ----------


@pytest.fixture
async def store() -> AsyncIterator[QdrantListingStore]:
    client = make_client(":memory:", None)
    yield QdrantListingStore(client, alias="listings_test")
    await client.close()


async def test_index_creates_versioned_collection_and_alias(store: QdrantListingStore) -> None:
    listings = _listings()
    result = await index_listings(
        listings, store=store, embedder=FakeEmbedder(), dataset_version="v1", batch_size=2
    )
    assert result.switched
    assert result.points == 3
    assert result.collection.startswith("listings_test__v1__")
    assert await store.alias_target() == result.collection
    assert await store.count() == 3
    check = await store.readiness_check()
    assert check.ok

    point = (await store.client.retrieve(store.alias, [point_id(listings[0].listing_id)]))[0]
    assert point.payload is not None
    assert point.payload["listing_id"] == listings[0].listing_id


async def test_reindex_same_version_is_skipped(store: QdrantListingStore) -> None:
    embedder = FakeEmbedder()
    await index_listings(_listings(), store=store, embedder=embedder, dataset_version="v1")
    calls = embedder.calls
    again = await index_listings(_listings(), store=store, embedder=embedder, dataset_version="v1")
    assert again.skipped
    assert embedder.calls == calls  # nothing re-embedded


async def test_new_version_switches_alias_and_keeps_one_back(store: QdrantListingStore) -> None:
    embedder = FakeEmbedder()
    v1 = await index_listings(_listings(), store=store, embedder=embedder, dataset_version="v1")
    v2 = await index_listings(_listings(), store=store, embedder=embedder, dataset_version="v2")
    v3 = await index_listings(_listings()[:2], store=store, embedder=embedder, dataset_version="v3")

    assert v2.previous == v1.collection
    assert v3.previous == v2.collection
    assert v3.deleted == [v1.collection]  # v1 deleted, v2 kept for rollback
    assert await store.alias_target() == v3.collection
    assert await store.count() == 2


async def test_pilot_never_moves_the_alias(store: QdrantListingStore) -> None:
    embedder = FakeEmbedder()
    live = await index_listings(_listings(), store=store, embedder=embedder, dataset_version="v1")
    pilot = await index_listings(
        _listings()[:1], store=store, embedder=embedder, dataset_version="v2", pilot=True
    )
    assert pilot.collection.endswith("__pilot")
    assert not pilot.switched
    assert await store.alias_target() == live.collection


async def test_readiness_fails_without_alias(store: QdrantListingStore) -> None:
    check = await store.readiness_check()
    assert not check.ok
    assert check.detail is not None
    assert "run the ingest" in check.detail


async def test_old_versions_cleanup_never_touches_other_collections(
    store: QdrantListingStore,
) -> None:
    await store.client.create_collection("housing_data", vectors_config={})  # e.g. the old app's
    embedder = FakeEmbedder()
    for version in ("v1", "v2", "v3"):
        await index_listings(_listings(), store=store, embedder=embedder, dataset_version=version)
    names = {c.name for c in (await store.client.get_collections()).collections}
    assert "housing_data" in names
