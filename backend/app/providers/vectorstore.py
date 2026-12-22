"""Vector stores behind one interface, chosen by the VECTOR_STORE setting.

- `ListingVectorStore`: what the API and the ingest need from any vector store
- `QdrantListingStore`: Qdrant (server, Cloud, embedded or in-memory), with zero-downtime
  re-indexing: each version is its own collection and an alias is switched atomically
- `WeaviateListingStore` (app.providers.weaviate_store): Weaviate Cloud, hybrid BM25 + vector

Every store records which data version it holds as a "versioned name":
`<namespace>__<dataset version>__<model tag>`. /ready compares it with the stats DB.
"""

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from qdrant_client import AsyncQdrantClient, models

from app.schemas.common import CheckResult
from app.schemas.query import QueryFilters, ResolvedLocality

logger = logging.getLogger(__name__)

Hit = tuple[float, dict[str, Any]]  # (score, payload)


@dataclass(frozen=True, slots=True)
class VectorPoint:
    id: str  # UUID string
    vector: list[float]
    payload: dict[str, Any]


def model_tag(model_name: str) -> str:
    return hashlib.sha256(model_name.encode()).hexdigest()[:6]


def versioned_name(namespace: str, dataset_version: str, model_name: str) -> str:
    return f"{namespace}__{dataset_version}__{model_tag(model_name)}"


class ListingVectorStore(Protocol):
    kind: str
    namespace: str

    # ---------- read side (API) ----------
    async def search(
        self,
        vector: list[float],
        text: str,
        filters: QueryFilters,
        localities: Sequence[ResolvedLocality],
        limit: int,
    ) -> list[Hit]: ...

    async def live_version(self) -> str | None:
        """Versioned name of the data currently answering queries (None if there is none)."""
        ...

    async def live_count(self) -> int: ...

    async def readiness_check(self) -> CheckResult: ...

    # ---------- write side (ingest) ----------
    async def prepare(self, version: str, dimension: int, pilot: bool) -> str:
        """Create an empty target for `version`; returns its handle for upsert/count."""
        ...

    async def upsert(self, target: str, points: Sequence[VectorPoint]) -> None: ...

    async def target_count(self, target: str) -> int: ...

    async def activate(self, target: str) -> tuple[str | None, list[str]]:
        """Make `target` the live data. Returns (previous live target, targets deleted)."""
        ...

    async def close(self) -> None: ...


# =====================================================================================
# Qdrant
# =====================================================================================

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


def make_client(url: str, api_key: str | None, timeout_s: int = 30) -> AsyncQdrantClient:
    """`url` is an http(s) URL, ':memory:' (tests) or 'path:<dir>' (embedded, local dev)."""
    if url == ":memory:":
        return AsyncQdrantClient(location=":memory:")
    if url.startswith("path:"):
        return AsyncQdrantClient(path=url.removeprefix("path:"))
    return AsyncQdrantClient(url=url, api_key=api_key, timeout=timeout_s)


def qdrant_filter(
    filters: QueryFilters, localities: Sequence[ResolvedLocality]
) -> models.Filter | None:
    must: list[models.Condition] = []
    if filters.cities:
        must.append(models.FieldCondition(key="city", match=models.MatchAny(any=filters.cities)))
    if localities:
        # (city, locality) pairs, so "Saket, Delhi" never matches a "Saket" in another city
        must.append(
            models.Filter(
                should=[
                    models.Filter(
                        must=[
                            models.FieldCondition(
                                key="city", match=models.MatchValue(value=loc.city)
                            ),
                            models.FieldCondition(
                                key="locality_key", match=models.MatchValue(value=loc.locality_key)
                            ),
                        ]
                    )
                    for loc in localities
                ]
            )
        )
    for key, rng in (
        ("bedrooms", filters.bedrooms),
        ("price_inr", filters.price_inr),
        ("area_sqft", filters.area_sqft),
    ):
        if rng.is_set:
            must.append(
                models.FieldCondition(key=key, range=models.Range(gte=rng.min, lte=rng.max))
            )
    if filters.resale is not None:
        must.append(
            models.FieldCondition(key="resale", match=models.MatchValue(value=filters.resale))
        )
    for amenity in filters.amenities:
        must.append(models.FieldCondition(key="amenities", match=models.MatchValue(value=amenity)))
    return models.Filter(must=must) if must else None


class QdrantListingStore:
    """Dense vector search. The API reads through the alias (`namespace`); a re-index writes
    a new versioned collection, verifies it, then moves the alias in one atomic call. The
    previous collection is kept for rollback, older ones are deleted."""

    kind = "qdrant"

    def __init__(self, client: AsyncQdrantClient, alias: str) -> None:
        self.client = client
        self.alias = alias
        self.namespace = alias

    # ---------- read side ----------

    async def alias_target(self) -> str | None:
        response = await self.client.get_aliases()
        for item in response.aliases:
            if item.alias_name == self.alias:
                return item.collection_name
        return None

    async def live_version(self) -> str | None:
        return await self.alias_target()

    async def live_count(self) -> int:
        return (await self.client.count(self.alias, exact=True)).count

    async def count(self) -> int:  # kept for callers written before the shared interface
        return await self.live_count()

    async def search(
        self,
        vector: list[float],
        text: str,  # dense search only; Qdrant ignores the keyword text
        filters: QueryFilters,
        localities: Sequence[ResolvedLocality],
        limit: int,
    ) -> list[Hit]:
        response = await self.client.query_points(
            collection_name=self.alias,
            query=vector,
            query_filter=qdrant_filter(filters, localities),
            limit=limit,
            with_payload=True,
        )
        return [(point.score, point.payload or {}) for point in response.points]

    async def readiness_check(self) -> CheckResult:
        target = await self.alias_target()
        if target is None:
            return CheckResult(ok=False, detail=f"alias '{self.alias}' not found; run the ingest")
        count = await self.live_count()
        if count == 0:
            return CheckResult(ok=False, detail=f"collection '{target}' is empty")
        return CheckResult(ok=True, detail=f"{target}: {count} points")

    # ---------- write side (ingest only) ----------

    async def prepare(self, version: str, dimension: int, pilot: bool) -> str:
        name = version + ("__pilot" if pilot else "")
        await self.create_collection(name, dimension)
        return name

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

    async def upsert(self, target: str, points: Sequence[VectorPoint]) -> None:
        await self.client.upsert(
            collection_name=target,
            points=[
                models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points
            ],
            wait=True,
        )

    async def target_count(self, target: str) -> int:
        return (await self.client.count(target, exact=True)).count

    async def activate(self, target: str) -> tuple[str | None, list[str]]:
        previous = await self.switch_alias(target)
        keep = {target} | ({previous} if previous else set())  # one version back for rollback
        return previous, await self.delete_old_versions(keep=keep)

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

    async def all_vectors(self) -> dict[str, list[float]]:
        """listing_id -> vector for the live data (used to reuse embeddings in a new store)."""
        vectors: dict[str, list[float]] = {}
        offset: Any = None
        while True:
            points, offset = await self.client.scroll(
                self.alias,
                limit=1000,
                offset=offset,
                with_payload=["listing_id"],
                with_vectors=True,
            )
            for point in points:
                vector = point.vector
                if point.payload and isinstance(vector, list) and vector:
                    if not isinstance(vector[0], float | int):
                        raise TypeError("expected one unnamed dense vector per point")
                    vectors[str(point.payload["listing_id"])] = [float(v) for v in vector]
            if offset is None:
                return vectors

    async def close(self) -> None:
        await self.client.close()
