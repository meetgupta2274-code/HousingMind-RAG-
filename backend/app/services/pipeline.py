"""The query pipeline: parse -> exact stats -> example listings -> grounded, streamed answer.

`run` yields events so the same code serves the streaming (SSE) and the plain JSON endpoint:
  filters -> stats -> sources -> token* -> done
"""

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from app.core.errors import ServiceUnavailableError
from app.providers.llm import LLM, StreamResult, Usage
from app.schemas.query import (
    AppliedFilters,
    QueryPlan,
    ResolvedLocality,
    SourceListing,
    StatsResult,
    Timings,
    TokenUsage,
)
from app.services.answer import build_messages, out_of_scope_answer
from app.services.cache import AnswerCache, CachedAnswer
from app.services.query_parser import QueryParser, resolve_localities
from app.services.retrieval import RetrievalService
from app.services.stats import Catalog, StatsService

logger = logging.getLogger(__name__)

EventName = Literal["filters", "stats", "sources", "token", "done"]


@dataclass(frozen=True, slots=True)
class PipelineEvent:
    event: EventName
    data: Any


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class QueryPipeline:
    def __init__(
        self,
        catalog: Catalog,
        parser: QueryParser,
        stats: StatsService,
        retrieval: RetrievalService,
        llm: LLM | None,
        cache: AnswerCache | None = None,
    ) -> None:
        self.catalog = catalog
        self.cache = cache
        self.parser = parser
        self.stats = stats
        self.retrieval = retrieval
        self.llm = llm
        self.cities = list(catalog.cities)
        self.listings_total = sum(catalog.cities.values())

    def _applied(
        self, plan: QueryPlan, localities: list[ResolvedLocality], unmatched: list[str]
    ) -> AppliedFilters:
        f = plan.filters
        return AppliedFilters(
            intent=plan.intent,
            cities=f.cities,
            localities=localities,
            unmatched_localities=unmatched,
            bedrooms=f.bedrooms,
            price_inr=f.price_inr,
            area_sqft=f.area_sqft,
            resale=f.resale,
            amenities=f.amenities,
            group_by=plan.group_by,
            sort_by=plan.sort_by,
            unsupported_places=plan.unsupported_places,
            parser=plan.source,
        )

    async def run(self, question: str) -> AsyncIterator[PipelineEvent]:
        """Answer from the cache when possible; otherwise run the pipeline and cache the result."""
        cached = self.cache.get(question) if self.cache else None
        if cached is not None:
            started = time.perf_counter()
            yield PipelineEvent("filters", cached.filters)
            yield PipelineEvent("stats", cached.stats)
            yield PipelineEvent("sources", cached.sources)
            yield PipelineEvent("token", cached.text)
            logger.info("query answered from cache")
            yield PipelineEvent(
                "done",
                {
                    **cached.done,
                    "timings": Timings(total_ms=_ms(started)),
                    "usage": TokenUsage(),
                    "cached": True,
                },
            )
            return

        parts: dict[str, Any] = {}
        text: list[str] = []
        async for event in self._run_fresh(question):
            if event.event == "token":
                text.append(event.data)
            else:
                parts[event.event] = event.data
            yield event

        # Cache only complete answers built with the LLM parser (not the degraded rules mode).
        done = parts.get("done") or {}
        filters = parts.get("filters")
        if (
            self.cache is not None
            and done.get("finish_reason") == "stop"
            and isinstance(filters, AppliedFilters)
            and filters.parser == "llm"
        ):
            self.cache.put(
                question,
                CachedAnswer(
                    filters, parts.get("stats"), parts.get("sources"), "".join(text), done
                ),
            )

    async def _run_fresh(self, question: str) -> AsyncIterator[PipelineEvent]:
        started = time.perf_counter()
        timings = Timings()
        usage = Usage()

        # 1. understand the question
        step = time.perf_counter()
        plan, parse_usage = await self.parser.parse(question)
        usage.add(parse_usage.prompt_tokens, parse_usage.completion_tokens)
        localities, unmatched = resolve_localities(
            plan.filters.localities, self.catalog, plan.filters.cities
        )
        applied = self._applied(plan, localities, unmatched)
        timings.parse_ms = _ms(step)

        if plan.intent == "out_of_scope":
            yield PipelineEvent("filters", applied)
            yield PipelineEvent("stats", None)
            yield PipelineEvent("sources", [])
            yield PipelineEvent(
                "token",
                out_of_scope_answer(self.cities, self.listings_total, plan.unsupported_places),
            )
            timings.total_ms = _ms(started)
            yield PipelineEvent("done", self._done(timings, usage, plan, None, [], "stop"))
            return

        if self.llm is None:
            raise ServiceUnavailableError("The answer service is not configured.")

        # 2. exact statistics over every matching listing
        step = time.perf_counter()
        stats = await self.stats.stats(plan.filters, localities, plan.group_by, plan.sort_by)
        unknown = [key for key, stated in stats.amenity_coverage.items() if stated == 0]
        if unknown and stats.overall.count == 0:
            # No matching listing says anything about these amenities, so "0 results" would only
            # reflect missing data. Drop them and tell the user the data cannot confirm them.
            kept = [a for a in plan.filters.amenities if a not in unknown]
            plan = plan.model_copy(
                update={"filters": plan.filters.model_copy(update={"amenities": kept})}
            )
            applied = applied.model_copy(update={"amenities": kept, "relaxed_amenities": unknown})
            stats = await self.stats.stats(plan.filters, localities, plan.group_by, plan.sort_by)
        timings.stats_ms = _ms(step)
        yield PipelineEvent("filters", applied)
        yield PipelineEvent("stats", stats)

        # 3. example listings: vector search, or an ordered lookup for "cheapest" etc.
        listings: list[SourceListing] = []
        # a ranking question ("cheapest 2 BHK") wants listings; a group comparison does not
        ranked = plan.sort_by != "relevance" and plan.group_by == "none"
        if plan.intent in ("listings", "both") or ranked:
            step = time.perf_counter()
            listings = await self.retrieval.find(plan, localities)
            timings.retrieval_ms = _ms(step)
        yield PipelineEvent("sources", listings)

        # 4. grounded answer, streamed
        step = time.perf_counter()
        messages = build_messages(
            question,
            applied,
            stats,
            listings,
            cities=self.cities,
            listings_total=self.listings_total,
        )
        result = StreamResult()
        async for token in self.llm.stream(messages, result):
            yield PipelineEvent("token", token)
        usage.add(result.usage.prompt_tokens, result.usage.completion_tokens)
        timings.answer_ms = _ms(step)
        timings.total_ms = _ms(started)
        yield PipelineEvent(
            "done", self._done(timings, usage, plan, stats, listings, result.finish_reason)
        )

    def _done(
        self,
        timings: Timings,
        usage: Usage,
        plan: QueryPlan,
        stats: StatsResult | None,
        listings: list[SourceListing],
        finish_reason: str | None,
    ) -> dict[str, Any]:
        logger.info(
            "query answered",
            extra={
                "intent": plan.intent,
                "parser": plan.source,
                "matches": stats.overall.count if stats else None,
                "sources": len(listings),
                "finish_reason": finish_reason,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                **timings.model_dump(),
            },
        )
        return {
            "timings": timings,
            "usage": TokenUsage(
                prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens
            ),
            "finish_reason": finish_reason,
            "cached": False,
        }
