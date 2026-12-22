"""Weaviate Cloud vector store with hybrid search (BM25 keywords + dense vectors).

Hybrid search fuses two rankings: BM25 over the listing text and locality name (exact words,
rare names) and vector similarity (meaning). `alpha` sets the mix: 1 = vectors only,
0 = keywords only. Metadata filters (city, BHK, price...) restrict both.

The free tier allows ONE collection, so a re-index replaces the data in place (brief downtime)
instead of switching an alias. The data version is kept in the collection description, so
/ready can still prove the index matches the stats DB.
"""

import logging
import re
from collections.abc import Sequence
from typing import Any

import weaviate
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.data import DataObject
from weaviate.classes.init import AdditionalConfig, Auth, Timeout
from weaviate.classes.query import Filter, HybridFusion, MetadataQuery
from weaviate.collections.classes.filters import _Filters

from app.providers.vectorstore import Hit, VectorPoint
from app.schemas.common import CheckResult
from app.schemas.query import QueryFilters, ResolvedLocality

logger = logging.getLogger(__name__)

_VERSION = re.compile(r"version=(\S+)")

# Exact-match fields use FIELD tokenization (whole value); free text uses WORD for BM25.
PROPERTIES = [
    Property(name="listing_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
    Property(name="city", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
    Property(name="locality", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
    Property(name="locality_key", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
    Property(name="price_inr", data_type=DataType.INT),
    Property(name="area_sqft", data_type=DataType.INT),
    Property(name="price_per_sqft", data_type=DataType.INT),
    Property(name="bedrooms", data_type=DataType.INT),
    Property(name="resale", data_type=DataType.BOOL),
    Property(name="amenities", data_type=DataType.TEXT_ARRAY, tokenization=Tokenization.FIELD),
    Property(name="text", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
]
BM25_PROPERTIES = ["text", "locality"]


def weaviate_filter(
    filters: QueryFilters, localities: Sequence[ResolvedLocality]
) -> _Filters | None:
    parts: list[_Filters] = []
    if filters.cities:
        parts.append(Filter.by_property("city").contains_any(filters.cities))
    if localities:
        # (city, locality) pairs, so "Saket, Delhi" never matches a "Saket" in another city
        pairs = [
            Filter.all_of(
                [
                    Filter.by_property("city").equal(loc.city),
                    Filter.by_property("locality_key").equal(loc.locality_key),
                ]
            )
            for loc in localities
        ]
        parts.append(pairs[0] if len(pairs) == 1 else Filter.any_of(pairs))
    for key, rng in (
        ("bedrooms", filters.bedrooms),
        ("price_inr", filters.price_inr),
        ("area_sqft", filters.area_sqft),
    ):
        if rng.min is not None:
            parts.append(Filter.by_property(key).greater_or_equal(rng.min))
        if rng.max is not None:
            parts.append(Filter.by_property(key).less_or_equal(rng.max))
    if filters.resale is not None:
        parts.append(Filter.by_property("resale").equal(filters.resale))
    if filters.amenities:
        parts.append(Filter.by_property("amenities").contains_all(filters.amenities))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else Filter.all_of(parts)


def version_from_description(description: str | None) -> str | None:
    match = _VERSION.search(description or "")
    return match.group(1) if match else None


def normalise_url(url: str) -> str:
    return url if url.startswith(("http://", "https://")) else f"https://{url}"


class WeaviateListingStore:
    kind = "weaviate"

    def __init__(
        self,
        client: weaviate.WeaviateAsyncClient,
        collection: str,
        namespace: str,
        alpha: float,
    ) -> None:
        self.client = client
        self.collection_name = collection
        self.namespace = namespace
        self.alpha = alpha

    @classmethod
    async def connect(
        cls,
        url: str,
        api_key: str,
        *,
        collection: str,
        namespace: str,
        alpha: float,
        init_timeout_s: int = 30,
    ) -> "WeaviateListingStore":
        client = weaviate.use_async_with_weaviate_cloud(
            cluster_url=normalise_url(url),
            auth_credentials=Auth.api_key(api_key),
            # the first gRPC handshake can take a few seconds from far away
            additional_config=AdditionalConfig(
                timeout=Timeout(init=init_timeout_s, query=30, insert=120)
            ),
        )
        await client.connect()
        return cls(client, collection, namespace, alpha)

    def _collection(self) -> Any:
        return self.client.collections.get(self.collection_name)

    # ---------- read side ----------

    async def search(
        self,
        vector: list[float],
        text: str,
        filters: QueryFilters,
        localities: Sequence[ResolvedLocality],
        limit: int,
    ) -> list[Hit]:
        response = await self._collection().query.hybrid(
            query=text,
            vector=vector,
            alpha=self.alpha,
            query_properties=BM25_PROPERTIES,
            fusion_type=HybridFusion.RELATIVE_SCORE,
            filters=weaviate_filter(filters, localities),
            limit=limit,
            return_metadata=MetadataQuery(score=True),
        )
        hits: list[Hit] = []
        for obj in response.objects:
            score = obj.metadata.score if obj.metadata and obj.metadata.score is not None else 0.0
            hits.append((float(score), dict(obj.properties)))
        return hits

    async def live_version(self) -> str | None:
        if not await self.client.collections.exists(self.collection_name):
            return None
        config = await self._collection().config.get()
        return version_from_description(config.description)

    async def live_count(self) -> int:
        if not await self.client.collections.exists(self.collection_name):
            return 0
        result = await self._collection().aggregate.over_all(total_count=True)
        return int(result.total_count or 0)

    async def readiness_check(self) -> CheckResult:
        version = await self.live_version()
        if version is None:
            return CheckResult(
                ok=False, detail=f"collection '{self.collection_name}' missing; run the ingest"
            )
        count = await self.live_count()
        if count == 0:
            return CheckResult(ok=False, detail=f"collection '{self.collection_name}' is empty")
        return CheckResult(ok=True, detail=f"{self.collection_name} ({version}): {count} objects")

    # ---------- write side (ingest only) ----------

    async def prepare(self, version: str, dimension: int, pilot: bool) -> str:
        """Free tier = one collection: drop ours (never any other name) and create it empty."""
        if await self.client.collections.exists(self.collection_name):
            logger.warning("replacing collection", extra={"collection": self.collection_name})
            await self.client.collections.delete(self.collection_name)
        tag = version + ("__pilot" if pilot else "")
        await self.client.collections.create(
            name=self.collection_name,
            description=f"HousingMind listings. version={tag} dim={dimension}",
            properties=PROPERTIES,
            vector_config=Configure.Vectors.self_provided(),
        )
        return self.collection_name

    async def upsert(self, target: str, points: Sequence[VectorPoint]) -> None:
        objects = [DataObject(properties=p.payload, uuid=p.id, vector=p.vector) for p in points]
        result = await self.client.collections.get(target).data.insert_many(objects)
        if result.has_errors:
            first = next(iter(result.errors.values()))
            raise RuntimeError(f"{len(result.errors)} objects failed to insert: {first.message}")

    async def target_count(self, target: str) -> int:
        result = await self.client.collections.get(target).aggregate.over_all(total_count=True)
        return int(result.total_count or 0)

    async def activate(self, target: str) -> tuple[str | None, list[str]]:
        return None, []  # data was written in place: it is live already

    async def close(self) -> None:
        await self.client.close()
