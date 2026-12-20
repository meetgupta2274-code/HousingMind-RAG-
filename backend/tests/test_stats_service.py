from pathlib import Path

import pytest

from app.schemas.query import NumRange, QueryFilters, ResolvedLocality
from app.services.stats import StatsService, build_where
from tests.pipeline_fixtures import build_sample_db


@pytest.fixture(scope="module")
def stats(tmp_path_factory: pytest.TempPathFactory) -> StatsService:
    return StatsService(build_sample_db(tmp_path_factory.mktemp("db") / "s.sqlite"))


POWAI = ResolvedLocality(city="Mumbai", locality="Powai", locality_key="powai")


async def test_overall_numbers_are_exact(stats: StatsService) -> None:
    result = await stats.stats(
        QueryFilters(cities=["Mumbai"], bedrooms=NumRange(min=3, max=3)), [POWAI]
    )
    s = result.overall
    assert s.count == 3
    assert s.price_median == 30_000_000
    assert s.price_mean == 30_000_000
    assert (s.price_min, s.price_max) == (20_000_000, 40_000_000)
    assert s.area_median == 1500


async def test_no_match_gives_count_zero(stats: StatsService) -> None:
    result = await stats.stats(QueryFilters(cities=["Chennai"]), [])
    assert result.overall.count == 0
    assert result.overall.price_median is None


async def test_amenity_filter_and_coverage(stats: StatsService) -> None:
    result = await stats.stats(QueryFilters(cities=["Mumbai"], amenities=["gym"]), [])
    assert result.overall.count == 1  # only one listing says gym = yes
    assert result.amenity_coverage == {"gym": 2}  # two listings state gym at all

    powai = await stats.stats(QueryFilters(amenities=["gym"]), [POWAI])
    assert powai.overall.count == 0
    assert powai.amenity_coverage == {"gym": 0}  # unknown, not "no"


async def test_group_by_city_skips_tiny_groups(stats: StatsService) -> None:
    result = await stats.stats(QueryFilters(), [], group_by="city")
    groups = {g.group: g.count for g in result.groups}
    assert groups == {"Mumbai": 6, "Kolkata": 3}  # Delhi and Bangalore have only 2
    assert result.groups_total == 2


async def test_group_sorting_by_price(stats: StatsService) -> None:
    result = await stats.stats(QueryFilters(), [], group_by="city", sort_by="price_low")
    assert [g.group for g in result.groups] == ["Kolkata", "Mumbai"]


async def test_sorted_listings(stats: StatsService) -> None:
    cheapest = await stats.sorted_listings(QueryFilters(cities=["Mumbai"]), [], "price_low", 2)
    assert [x.price_inr for x in cheapest] == [15_000_000, 16_000_000]
    assert [x.ref for x in cheapest] == [1, 2]
    biggest = await stats.sorted_listings(QueryFilters(), [], "area_large", 1)
    assert biggest[0].area_sqft == 1600


async def test_resale_filter(stats: StatsService) -> None:
    result = await stats.stats(QueryFilters(resale=True), [])
    assert result.overall.count == 2


def test_where_uses_parameters_only() -> None:
    hostile = ResolvedLocality(city="Mumbai", locality="x", locality_key="x' OR 1=1 --")
    where, params = build_where(
        QueryFilters(cities=["Mumbai'; DROP TABLE listings; --"], price_inr=NumRange(max=5)),
        [hostile],
    )
    assert "DROP" not in where
    assert "OR 1=1" not in where
    assert "Mumbai'; DROP TABLE listings; --" in params
    assert "x' OR 1=1 --" in params


def test_unknown_amenity_never_reaches_sql() -> None:
    with pytest.raises(ValueError, match="unknown amenity"):
        build_where(QueryFilters(amenities=["gym = 1 OR 1"]), [])


async def test_readiness(stats: StatsService, tmp_path: Path) -> None:
    assert (await stats.readiness_check()).ok
    with pytest.raises(FileNotFoundError):
        await StatsService(tmp_path / "missing.sqlite").readiness_check()


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("salt lake sec iii", "Salt Lake Sec III"),
        ("N S C Bose Road", "N S C Bose Road"),  # has capitals: kept as written
        ("DLF Phase 2", "DLF Phase 2"),
        ("whitefield", "Whitefield"),
    ],
)
def test_display_locality(raw: str, shown: str) -> None:
    from app.domain.listing import display_locality

    assert display_locality(raw) == shown
