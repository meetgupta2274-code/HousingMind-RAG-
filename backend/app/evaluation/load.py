"""Load check for the parts of the system this project owns (no LLM calls, no quota used).

    python -m app.evaluation.load data                 # stats + vector search, in-process
    python -m app.evaluation.load http --url http://localhost:8000
        # HTTP layer of a running server: /health, /api/v1/meta, and cached answers
        # (start that server with RATE_LIMIT_PER_MINUTE=0, or the limiter stops the test)

LLM latency is measured by the evaluation (python -m app.evaluation), not here: on a free
tier it is bounded by the provider's quota, not by this code.
"""

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.schemas.query import NumRange, QueryFilters, QueryPlan
from app.services.container import build_services
from app.services.query_parser import resolve_localities


def summarise(name: str, latencies_ms: list[float], seconds: float, errors: int) -> dict[str, Any]:
    ordered = sorted(latencies_ms)

    def pct(p: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(p * len(ordered)))], 1) if ordered else 0.0

    return {
        "test": name,
        "requests": len(latencies_ms) + errors,
        "errors": errors,
        "throughput_per_s": round(len(latencies_ms) / seconds, 1) if seconds else 0,
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "max_ms": round(max(ordered), 1) if ordered else 0,
        "mean_ms": round(statistics.fmean(ordered), 1) if ordered else 0,
    }


async def hammer(
    name: str, work: Callable[[int], Awaitable[None]], total: int, concurrency: int
) -> dict[str, Any]:
    latencies: list[float] = []
    errors = 0
    queue = iter(range(total))

    async def worker() -> None:
        nonlocal errors
        for index in queue:
            started = time.perf_counter()
            try:
                await work(index)
                latencies.append((time.perf_counter() - started) * 1000)
            except Exception:
                errors += 1

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return summarise(name, latencies, time.perf_counter() - started, errors)


def random_plan(rng: random.Random, cities: list[str], localities: list[str]) -> QueryPlan:
    filters = QueryFilters(
        cities=[rng.choice(cities)] if rng.random() < 0.7 else [],
        localities=[rng.choice(localities)] if rng.random() < 0.3 else [],
        bedrooms=NumRange(min=b, max=b) if (b := rng.choice([None, 1, 2, 3, 4])) else NumRange(),
        price_inr=NumRange(max=rng.choice([None, 5_000_000, 10_000_000, 30_000_000])),
        amenities=["gym"] if rng.random() < 0.15 else [],
    )
    return QueryPlan(
        intent="both",
        filters=filters,
        group_by=rng.choice(["none", "none", "city", "locality"]),
        sort_by=rng.choice(["relevance", "relevance", "price_low"]),
        search_text=rng.choice(["spacious family flat", "affordable home near metro", "luxury"]),
    )


async def data_path(total: int, concurrency: int) -> list[dict[str, Any]]:
    settings = get_settings()
    services = await build_services(settings)
    catalog = services.catalog
    rng = random.Random(7)  # noqa: S311 - test data, not security
    plans = [
        random_plan(rng, list(catalog.cities), [x.locality for x in catalog.localities])
        for _ in range(total)
    ]
    resolved = [
        resolve_localities(p.filters.localities, catalog, p.filters.cities)[0] for p in plans
    ]
    pipeline = services.pipeline

    async def stats(i: int) -> None:
        p = plans[i]
        await pipeline.stats.stats(p.filters, resolved[i], p.group_by, p.sort_by)

    async def retrieval(i: int) -> None:
        await pipeline.retrieval.find(plans[i], resolved[i])

    try:
        return [
            await hammer("stats (SQLite, exact)", stats, total, concurrency),
            await hammer("retrieval (embed + Qdrant / ordered SQL)", retrieval, total, concurrency),
        ]
    finally:
        await services.aclose()


async def http_layer(url: str, total: int, concurrency: int) -> list[dict[str, Any]]:
    question = {"question": "What is the median price of a 2 BHK in Chennai?"}
    async with httpx.AsyncClient(base_url=url, timeout=60) as client:
        # one real answer first, so the rest are served from the answer cache
        warm = await client.post("/api/v1/query", json=question)
        warm.raise_for_status()

        async def get(path: str) -> Callable[[int], Awaitable[None]]:
            async def work(_: int) -> None:
                (await client.get(path)).raise_for_status()

            return work

        async def cached_stream(_: int) -> None:
            async with client.stream("POST", "/api/v1/query/stream", json=question) as response:
                response.raise_for_status()
                body = "".join([chunk async for chunk in response.aiter_text()])
                if "event: done" not in body:
                    raise RuntimeError("stream did not finish")

        return [
            await hammer("GET /health", await get("/health"), total, concurrency),
            await hammer("GET /api/v1/meta", await get("/api/v1/meta"), total, concurrency),
            await hammer("POST /query/stream (cached)", cached_stream, total, concurrency),
        ]


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation.load", description=__doc__)
    parser.add_argument("mode", choices=["data", "http"])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    configure_logging("WARNING", json_logs=False)
    if args.mode == "data":
        results = asyncio.run(data_path(args.requests, args.concurrency))
    else:
        results = asyncio.run(http_layer(args.url, args.requests, args.concurrency))
    for row in results:
        print(json.dumps(row))
    return 0 if all(r["errors"] == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
