"""Find example listings for the answer.

- sort_by == relevance: semantic vector search, restricted by the same filters as the stats
- any other sort (cheapest, biggest, ...): exact ordered lookup in SQLite, since "cheapest"
  is a database question, not a similarity question
"""

from collections.abc import Sequence

from qdrant_client import models

from app.domain.listing import display_locality
from app.providers.embeddings import Embedder
from app.providers.vectorstore import QdrantListingStore
from app.schemas.query import QueryFilters, QueryPlan, ResolvedLocality, SourceListing
from app.services.stats import StatsService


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


class RetrievalService:
    def __init__(
        self, store: QdrantListingStore, embedder: Embedder, stats: StatsService, top_k: int
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.stats = stats
        self.top_k = top_k

    async def find(
        self, plan: QueryPlan, localities: Sequence[ResolvedLocality]
    ) -> list[SourceListing]:
        if plan.sort_by != "relevance":
            return await self.stats.sorted_listings(
                plan.filters, localities, plan.sort_by, self.top_k
            )
        vector = await self.embedder.embed_query(plan.search_text)
        hits = await self.store.search(vector, qdrant_filter(plan.filters, localities), self.top_k)
        return [
            SourceListing(
                ref=index,
                listing_id=payload["listing_id"],
                city=payload["city"],
                locality=display_locality(payload["locality"]),
                bedrooms=payload["bedrooms"],
                area_sqft=payload["area_sqft"],
                price_inr=payload["price_inr"],
                price_per_sqft=payload["price_per_sqft"],
                resale=payload["resale"],
                amenities=payload.get("amenities", []),
                score=round(score, 4),
            )
            for index, (score, payload) in enumerate(hits, start=1)
        ]
