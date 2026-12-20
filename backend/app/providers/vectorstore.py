"""Qdrant vector store with zero-downtime re-indexing.

The API always reads through an alias (e.g. `housing_listings`). A re-index writes a new
versioned collection (`housing_listings__<data version>__<model tag>`), checks it, and then
moves the alias in one atomic call. The previous collection is kept for rollback; older
ones are deleted.
"""

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from app.schemas.common import CheckResult

logger = logging.getLogger(__name__)

# payload field -> index type. Every field the API filters on must be indexed.
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "city": models.PayloadSchemaType.KEYWORD,
    "locality_key": models.PayloadSchemaType.KEYWORD,
    "bedrooms": models.PayloadSchemaType.INTEGER,
    "price_inr": models.PayloadSchemaType.INTEGER,
    "area_sqft": models.PayloadSchemaType.INTEGER,
    "resale": models.PayloadSchemaType.BOOL,
    "amenities": models.PayloadSchemaType.KEYWORD,
}


@dataclass(frozen=True, slots=True)
class VectorPoint:
    id: str  # UUID string
    vector: list[float]
    payload: dict[str, Any]


def make_client(url: str, api_key: str | None, timeout_s: int = 30) -> AsyncQdrantClient:
    """`url` is an http(s) URL, ':memory:' (tests) or 'path:<dir>' (embedded, local dev)."""
    if url == ":memory:":
        return AsyncQdrantClient(location=":memory:")
    if url.startswith("path:"):
        return AsyncQdrantClient(path=url.removeprefix("path:"))
    return AsyncQdrantClient(url=url, api_key=api_key, timeout=timeout_s)


def model_tag(model_name: str) -> str:
    return hashlib.sha256(model_name.encode()).hexdigest()[:6]


def versioned_name(alias: str, dataset_version: str, model_name: str) -> str:
    return f"{alias}__{dataset_version}__{model_tag(model_name)}"


class QdrantListingStore:
    def __init__(self, client: AsyncQdrantClient, alias: str) -> None:
        self.client = client
        self.alias = alias

    # ---------- read side ----------

    async def alias_target(self) -> str | None:
        response = await self.client.get_aliases()
        for item in response.aliases:
            if item.alias_name == self.alias:
                return item.collection_name
        return None

    async def count(self) -> int:
        return (await self.client.count(self.alias, exact=True)).count

    async def search(
        self, vector: list[float], query_filter: models.Filter | None, limit: int
    ) -> list[tuple[float, dict[str, Any]]]:
        response = await self.client.query_points(
            collection_name=self.alias,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [(point.score, point.payload or {}) for point in response.points]

    async def readiness_check(self) -> CheckResult:
        target = await self.alias_target()
        if target is None:
            return CheckResult(ok=False, detail=f"alias '{self.alias}' not found; run the ingest")
        count = await self.count()
        if count == 0:
            return CheckResult(ok=False, detail=f"collection '{target}' is empty")
        return CheckResult(ok=True, detail=f"{target}: {count} points")

    # ---------- write side (ingest only) ----------

    async def create_collection(self, name: str, dimension: int) -> None:
        if await self.client.collection_exists(name):
            logger.info("dropping unfinished collection", extra={"collection": name})
            await self.client.delete_collection(name)
        await self.client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
        for field_name, schema in PAYLOAD_INDEXES.items():
            await self.client.create_payload_index(name, field_name=field_name, field_schema=schema)

    async def upsert(self, name: str, points: Sequence[VectorPoint]) -> None:
        await self.client.upsert(
            collection_name=name,
            points=[
                models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points
            ],
            wait=True,
        )

    async def switch_alias(self, name: str) -> str | None:
        """Point the alias at `name` atomically. Returns the collection it pointed to before."""
        previous = await self.alias_target()
        actions: list[models.CreateAliasOperation | models.DeleteAliasOperation] = []
        if previous is not None:
            actions.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self.alias))
            )
        actions.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=name, alias_name=self.alias)
            )
        )
        await self.client.update_collection_aliases(change_aliases_operations=actions)
        return previous

    async def delete_old_versions(self, keep: set[str]) -> list[str]:
        """Delete this alias's versioned collections except `keep`. Never touches other names."""
        prefix = f"{self.alias}__"
        response = await self.client.get_collections()
        deleted = []
        for collection in response.collections:
            if collection.name.startswith(prefix) and collection.name not in keep:
                await self.client.delete_collection(collection.name)
                deleted.append(collection.name)
        return deleted
