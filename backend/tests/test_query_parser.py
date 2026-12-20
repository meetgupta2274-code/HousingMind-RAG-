from pathlib import Path

import pytest

from app.providers.llm import LLMError
from app.schemas.query import NumRange, QueryFilters, QueryPlan
from app.services.query_parser import (
    QueryParser,
    parse_with_rules,
    plan_schema,
    resolve_localities,
    sanitize,
)
from app.services.stats import Catalog, StatsService
from tests.pipeline_fixtures import FakeLLM, build_sample_db, llm_plan


@pytest.fixture(scope="module")
def catalog(tmp_path_factory: pytest.TempPathFactory) -> Catalog:
    path = build_sample_db(tmp_path_factory.mktemp("db") / "t.sqlite")
    return StatsService(path).load_catalog()


# ---------- rules parser ----------


@pytest.mark.parametrize(
    ("question", "cities"),
    [
        ("2 bhk in Bengaluru", ["Bangalore"]),
        ("flats in bombay", ["Mumbai"]),
        ("calcutta vs madras", ["Kolkata", "Chennai"]),
        ("homes in new delhi", ["Delhi"]),
    ],
)
def test_rules_city_aliases(catalog: Catalog, question: str, cities: list[str]) -> None:
    assert sorted(parse_with_rules(question, catalog).filters.cities) == sorted(cities)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("3 BHK in Mumbai", NumRange(min=3, max=3)),
        ("2-3 bhk flats", NumRange(min=2, max=3)),
        ("4+ bhk villa", NumRange(min=4)),
        ("2 bedroom flat", NumRange(min=2, max=2)),
    ],
)
def test_rules_bedrooms(catalog: Catalog, question: str, expected: NumRange) -> None:
    assert parse_with_rules(question, catalog).filters.bedrooms == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("under 80 lakh", NumRange(max=8_000_000)),
        ("below Rs 1.5 crore", NumRange(max=15_000_000)),
        ("between 50 lakh and 1 cr", NumRange(min=5_000_000, max=10_000_000)),
        ("60-90 lakhs", NumRange(min=6_000_000, max=9_000_000)),
        ("above 2 crore", NumRange(min=20_000_000)),
    ],
)
def test_rules_price(catalog: Catalog, question: str, expected: NumRange) -> None:
    assert parse_with_rules(f"2 bhk in Mumbai {question}", catalog).filters.price_inr == expected


def test_rules_amenities_resale_and_localities(catalog: Catalog) -> None:
    plan = parse_with_rules("resale 3 bhk in powai with swimming pool and gym", catalog)
    assert plan.filters.resale is True
    assert set(plan.filters.amenities) == {"swimming_pool", "gym"}
    assert plan.filters.localities == ["Powai"]
    assert plan.source == "rules"


def test_rules_intents_grouping_and_sorting(catalog: Catalog) -> None:
    stats = parse_with_rules("average price of 2 bhk in Chennai", catalog)
    assert stats.intent == "statistics"
    listings = parse_with_rules("show me 2 bhk flats in Chennai", catalog)
    assert listings.intent == "listings"
    grouped = parse_with_rules("which localities in Mumbai are cheapest", catalog)
    assert grouped.group_by == "locality"
    assert grouped.sort_by == "price_low"


def test_rules_out_of_scope_city(catalog: Catalog) -> None:
    plan = parse_with_rules("2 bhk price in Pune", catalog)
    assert plan.intent == "out_of_scope"
    assert plan.unsupported_places == ["Pune"]


# ---------- locality resolution ----------


def test_resolve_exact_prefix_and_suffix(catalog: Catalog) -> None:
    found, missing = resolve_localities(["Whitefield", "salt lake", "Gurgaon"], catalog, [])
    keys = {(x.city, x.locality_key) for x in found}
    assert ("Bangalore", "whitefield") in keys
    assert ("Bangalore", "whitefield hope farm junction") in keys  # prefix
    assert ("Kolkata", "salt lake city") in keys  # prefix
    assert ("Delhi", "sector 49 gurgaon") in keys  # suffix (NCR)
    assert missing == []


def test_resolve_fuzzy_and_unmatched(catalog: Catalog) -> None:
    found, missing = resolve_localities(["Powaii", "Atlantis"], catalog, [])
    assert [x.locality for x in found] == ["Powai"]
    assert missing == ["Atlantis"]


def test_resolve_respects_city_filter(catalog: Catalog) -> None:
    found, missing = resolve_localities(["Saket"], catalog, ["Mumbai"])
    assert found == []
    assert missing == ["Saket"]


# ---------- sanitize: the gate before the database ----------


def test_sanitize_drops_unknown_values(catalog: Catalog) -> None:
    plan = QueryPlan(
        intent="both",
        filters=QueryFilters(
            cities=["Mumbai", "Atlantis", "bombay"],
            amenities=["gym", "helipad", "gym"],
            localities=["  Powai  ", "", "x" * 200],
        ),
    )
    clean = sanitize(plan, catalog)
    assert clean.filters.cities == ["Mumbai"]
    assert clean.filters.amenities == ["gym"]
    assert clean.filters.localities == ["Powai", "x" * 80]


async def test_llm_zero_means_not_set(catalog: Catalog) -> None:
    # found by the eval: gpt-oss sometimes fills unused ranges with 0 instead of null
    zero = {"min": 0, "max": 0}
    llm = FakeLLM(plan=llm_plan(cities=["Kolkata"], bedrooms=zero, price_inr=zero, area_sqft=zero))
    plan, _ = await QueryParser(catalog, llm).parse("How many listings are there in Kolkata?")
    assert not plan.filters.bedrooms.is_set
    assert not plan.filters.price_inr.is_set
    assert not plan.filters.area_sqft.is_set


def test_num_range_swaps_reversed_bounds() -> None:
    assert NumRange(min=9, max=3) == NumRange(min=3, max=9)


# ---------- LLM path and fallback ----------


async def test_llm_plan_is_used_and_sanitized(catalog: Catalog) -> None:
    llm = FakeLLM(plan=llm_plan(intent="statistics", cities=["Mumbai"], amenities=["gym", "moat"]))
    plan, usage = await QueryParser(catalog, llm).parse("avg price with gym in Mumbai")
    assert plan.source == "llm"
    assert plan.filters.cities == ["Mumbai"]
    assert plan.filters.amenities == ["gym"]
    assert usage.prompt_tokens == 100
    # the question is passed as data, inside tags
    assert "<question>avg price with gym in Mumbai</question>" in llm.json_calls[0][1].content


@pytest.mark.parametrize(
    "llm",
    [
        FakeLLM(fail_json=LLMError("down")),
        FakeLLM(plan={"intent": "both"}),  # missing keys
        FakeLLM(plan=llm_plan(intent="nonsense")),  # invalid value
    ],
)
async def test_llm_failure_falls_back_to_rules(catalog: Catalog, llm: FakeLLM) -> None:
    plan, _ = await QueryParser(catalog, llm).parse("3 bhk in Mumbai under 1 crore")
    assert plan.source == "rules"
    assert plan.filters.cities == ["Mumbai"]
    assert plan.filters.price_inr.max == 10_000_000


async def test_no_llm_uses_rules(catalog: Catalog) -> None:
    plan, usage = await QueryParser(catalog, None).parse("2 bhk in Kolkata")
    assert plan.source == "rules"
    assert usage.prompt_tokens == 0


def test_schema_is_strict_and_lists_catalog_cities(catalog: Catalog) -> None:
    schema = plan_schema(catalog)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["properties"]["cities"]["items"]["enum"] == list(catalog.cities)


def test_catalog_loaded(tmp_path: Path) -> None:
    catalog = StatsService(build_sample_db(tmp_path / "c.sqlite")).load_catalog()
    assert catalog.cities["Mumbai"] == 6
    assert catalog.meta["dataset_version"] == "testv1"
