"""Exact statistics and sorted lookups over the SQLite stats DB (read-only).

SQL is built only from fixed column names; every user value goes in as a bound parameter.
"""

import asyncio
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from app.domain.listing import AMENITIES, display_locality
from app.ingest.stats_db import connect_read_only
from app.schemas.common import CheckResult
from app.schemas.query import (
    GroupBy,
    GroupSummary,
    QueryFilters,
    ResolvedLocality,
    SortBy,
    SourceListing,
    StatsResult,
    Summary,
)

MAX_GROUPS = 10
MIN_GROUP_SIZE = 3  # smaller groups are not reported: one listing is not a "median"

_SORT_SQL: dict[SortBy, str] = {
    "relevance": "price_inr ASC",  # not used for relevance; listings come from the vector store
    "price_low": "price_inr ASC",
    "price_high": "price_inr DESC",
    "price_per_sqft_low": "price_per_sqft ASC",
    "price_per_sqft_high": "price_per_sqft DESC",
    "area_large": "area_sqft DESC",
}
_GROUP_SQL: dict[GroupBy, str] = {
    "none": "''",
    "city": "city",
    "locality": "city || ' / ' || locality",
    "bedrooms": "bedrooms || ' BHK'",
}
_LISTING_COLUMNS = (
    "listing_id, city, locality, bedrooms, area_sqft, price_inr, price_per_sqft, resale, "
    + ", ".join(AMENITIES)
)


@dataclass(frozen=True, slots=True)
class Catalog:
    """Known cities and localities, loaded once at startup."""

    cities: dict[str, int]  # city -> listings
    localities: list[ResolvedLocality]
    meta: dict[str, str]


def build_where(
    filters: QueryFilters, localities: Sequence[ResolvedLocality]
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if filters.cities:
        clauses.append(f"city IN ({', '.join('?' * len(filters.cities))})")
        params.extend(filters.cities)
    if localities:
        clauses.append(
            "(" + " OR ".join("(city = ? AND locality_key = ?)" for _ in localities) + ")"
        )
        for loc in localities:
            params.extend([loc.city, loc.locality_key])
    for column, rng in (
        ("bedrooms", filters.bedrooms),
        ("price_inr", filters.price_inr),
        ("area_sqft", filters.area_sqft),
    ):
        if rng.min is not None:
            clauses.append(f"{column} >= ?")
            params.append(rng.min)
        if rng.max is not None:
            clauses.append(f"{column} <= ?")
            params.append(rng.max)
    if filters.resale is not None:
        clauses.append("resale = ?")
        params.append(int(filters.resale))
    for key in filters.amenities:
        if key not in AMENITIES:  # defence in depth; the parser already validates
            raise ValueError(f"unknown amenity {key!r}")
        clauses.append(f"{key} = 1")
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def _summary(prices: list[int], pps: list[int], areas: list[int]) -> Summary:
    if not prices:
        return Summary(count=0)
    if len(prices) >= 2:
        p25, _, p75 = statistics.quantiles(prices, n=4, method="inclusive")
    else:
        p25 = p75 = prices[0]
    return Summary(
        count=len(prices),
        price_mean=round(statistics.fmean(prices)),
        price_median=round(statistics.median(prices)),
        price_p25=round(p25),
        price_p75=round(p75),
        price_min=min(prices),
        price_max=max(prices),
        price_per_sqft_mean=round(statistics.fmean(pps)),
        price_per_sqft_median=round(statistics.median(pps)),
        area_median=round(statistics.median(areas)),
    )


class StatsService:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A short-lived read-only connection per call (cheap for SQLite, safe across threads)."""
        with closing(connect_read_only(self.db_path)) as connection:
            yield connection

    # ---------- startup ----------

    def load_catalog(self) -> Catalog:
        with self._connect() as connection:
            cities = dict(
                connection.execute(
                    "SELECT city, COUNT(*) FROM listings GROUP BY city ORDER BY city"
                ).fetchall()
            )
            # most common spelling is already stored; one row per (city, key)
            localities = [
                ResolvedLocality(city=city, locality=display_locality(name), locality_key=key)
                for city, name, key in connection.execute(
                    "SELECT city, MIN(locality), locality_key FROM listings "
                    "GROUP BY city, locality_key ORDER BY city, locality_key"
                )
            ]
            meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
        return Catalog(cities=cities, localities=localities, meta=meta)

    async def readiness_check(self) -> CheckResult:
        def check() -> CheckResult:
            with self._connect() as connection:
                (count,) = connection.execute("SELECT COUNT(*) FROM listings").fetchone()
            return CheckResult(ok=count > 0, detail=f"{count} listings")

        return await asyncio.to_thread(check)

    # ---------- queries ----------

    def _stats_sync(
        self, filters: QueryFilters, localities: Sequence[ResolvedLocality], group_by: GroupBy,
        sort_by: SortBy,
    ) -> StatsResult:  # fmt: skip
        where, params = build_where(filters, localities)
        group_expr = _GROUP_SQL[group_by]
        sql = f"SELECT {group_expr}, price_inr, price_per_sqft, area_sqft FROM listings{where}"  # noqa: S608
        buckets: dict[str, tuple[list[int], list[int], list[int]]] = defaultdict(
            lambda: ([], [], [])
        )
        all_prices: list[int] = []
        all_pps: list[int] = []
        all_areas: list[int] = []
        coverage: dict[str, int] = {}
        with self._connect() as connection:
            for group, price, pps, area in connection.execute(sql, params):
                all_prices.append(price)
                all_pps.append(pps)
                all_areas.append(area)
                if group_by != "none":
                    bucket = buckets[str(group)]
                    bucket[0].append(price)
                    bucket[1].append(pps)
                    bucket[2].append(area)
            if filters.amenities:
                # how many listings state each amenity at all (yes or no), within the other filters
                base = filters.model_copy(update={"amenities": []})
                base_where, base_params = build_where(base, localities)
                for key in filters.amenities:
                    joiner = " AND " if base_where else " WHERE "
                    coverage_sql = (
                        f"SELECT COUNT(*) FROM listings{base_where}{joiner}{key} IS NOT NULL"  # noqa: S608
                    )
                    (coverage[key],) = connection.execute(coverage_sql, base_params).fetchone()

        def label(name: str) -> str:
            if group_by != "locality":
                return name
            city, _, locality = name.partition(" / ")
            return f"{city} / {display_locality(locality)}"

        groups = [
            GroupSummary(group=label(name), **_summary(*values).model_dump())
            for name, values in buckets.items()
            if len(values[0]) >= MIN_GROUP_SIZE
        ]
        if sort_by == "price_low":
            groups.sort(key=lambda g: (g.price_median or 0, g.group))
        elif sort_by == "price_high":
            groups.sort(key=lambda g: (-(g.price_median or 0), g.group))
        elif sort_by == "price_per_sqft_low":
            groups.sort(key=lambda g: (g.price_per_sqft_median or 0, g.group))
        elif sort_by == "price_per_sqft_high":
            groups.sort(key=lambda g: (-(g.price_per_sqft_median or 0), g.group))
        else:
            groups.sort(key=lambda g: (-g.count, g.group))
        return StatsResult(
            overall=_summary(all_prices, all_pps, all_areas),
            group_by=group_by,
            groups=groups[:MAX_GROUPS],
            groups_total=len(groups),
            amenity_coverage=coverage,
        )

    async def stats(
        self,
        filters: QueryFilters,
        localities: Sequence[ResolvedLocality],
        group_by: GroupBy = "none",
        sort_by: SortBy = "relevance",
    ) -> StatsResult:
        return await asyncio.to_thread(self._stats_sync, filters, localities, group_by, sort_by)

    def _listings_sync(
        self, filters: QueryFilters, localities: Sequence[ResolvedLocality], sort_by: SortBy,
        limit: int,
    ) -> list[SourceListing]:  # fmt: skip
        where, params = build_where(filters, localities)
        sql = (
            f"SELECT {_LISTING_COLUMNS} FROM listings{where} "  # noqa: S608
            f"ORDER BY {_SORT_SQL[sort_by]}, listing_id LIMIT ?"
        )
        keys = list(AMENITIES)
        with self._connect() as connection:
            rows = connection.execute(sql, [*params, limit]).fetchall()
        return [
            SourceListing(
                ref=index,
                listing_id=row[0],
                city=row[1],
                locality=display_locality(row[2]),
                bedrooms=row[3],
                area_sqft=row[4],
                price_inr=row[5],
                price_per_sqft=row[6],
                resale=bool(row[7]),
                amenities=[k for k, v in zip(keys, row[8:], strict=True) if v == 1],
            )
            for index, row in enumerate(rows, start=1)
        ]

    async def sorted_listings(
        self,
        filters: QueryFilters,
        localities: Sequence[ResolvedLocality],
        sort_by: SortBy,
        limit: int,
    ) -> list[SourceListing]:
        return await asyncio.to_thread(self._listings_sync, filters, localities, sort_by, limit)
