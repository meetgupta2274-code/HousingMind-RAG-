"""Find example listings for the answer.

- sort_by == relevance: vector search (hybrid BM25 + vector on Weaviate), restricted by the
  same filters as the stats
- any other sort (cheapest, biggest, ...): exact ordered lookup in SQLite, since "cheapest"
  is a database question, not a similarity question
"""

from collections.abc import Sequence

from app.domain.listing import display_locality
from app.providers.embeddings import Embedder
from app.providers.vectorstore import ListingVectorStore
from app.schemas.query import QueryPlan, ResolvedLocality, SourceListing
from app.services.stats import StatsService


class RetrievalService:
    def __init__(
        self, store: ListingVectorStore, embedder: Embedder, stats: StatsService, top_k: int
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
        hits = await self.store.search(
            vector, plan.search_text, plan.filters, localities, self.top_k
        )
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
