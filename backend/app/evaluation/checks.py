"""Pure checking logic (unit-tested): understanding, exact numbers, and numbers quoted in text."""

import re
import statistics
from dataclasses import dataclass, field
from typing import Any

from app.schemas.query import AppliedFilters, StatsResult

_MONEY = re.compile(
    r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(crores?|cr\b|lakhs?|lacs?|l\b)", re.IGNORECASE
)
_PLAIN = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{2,3})+(?![\d])|(?<![\d.,])\d+(?![\d.,]*\d)")
_UNIT = {"cr": 10_000_000, "crore": 10_000_000, "l": 100_000, "lakh": 100_000, "lac": 100_000}


def money_values(text: str) -> list[float]:
    values = []
    for number, unit in _MONEY.findall(text):
        key = unit.lower().rstrip("s")
        values.append(float(number.replace(",", "")) * _UNIT[key])
    return values


def plain_numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _PLAIN.findall(text)]


def quotes(text: str, value: float, *, money: bool, rel_tol: float = 0.01) -> bool:
    """Does the text state `value` (within rounding)? Money may be written in lakh/crore."""
    candidates = money_values(text) if money else []
    candidates += plain_numbers(text)
    return any(abs(c - value) <= max(abs(value) * rel_tol, 1) for c in candidates)


@dataclass
class Truth:
    count: int
    mean_price: float | None
    median_price: float | None
    min_price: int | None
    mean_pps: float | None
    median_area: float | None

    @classmethod
    def from_rows(cls, rows: list[tuple[int, int, int]]) -> "Truth":
        if not rows:
            return cls(0, None, None, None, None, None)
        prices = [r[0] for r in rows]
        return cls(
            count=len(rows),
            mean_price=statistics.fmean(prices),
            median_price=statistics.median(prices),
            min_price=min(prices),
            mean_pps=statistics.fmean(r[1] for r in rows),
            median_area=statistics.median(r[2] for r in rows),
        )


@dataclass
class CaseResult:
    id: str
    question: str
    understood: bool = True
    numbers_exact: bool | None = None  # None = not applicable
    answer_quotes: bool | None = None
    problems: list[str] = field(default_factory=list)
    seconds: float = 0.0
    parser: str = ""

    @property
    def passed(self) -> bool:
        return (
            self.understood and self.numbers_exact is not False and self.answer_quotes is not False
        )


def check_understanding(expect: dict[str, Any], filters: AppliedFilters) -> list[str]:
    problems = []
    if "intent" in expect and filters.intent not in expect["intent"]:
        problems.append(f"intent {filters.intent!r}, expected one of {expect['intent']}")
    if "cities" in expect:
        implied = set(filters.cities) | {loc.city for loc in filters.localities}
        if implied != set(expect["cities"]):
            problems.append(f"cities {sorted(implied)}, expected {expect['cities']}")
    if "bedrooms" in expect:
        got = [filters.bedrooms.min, filters.bedrooms.max]
        if got != expect["bedrooms"]:
            problems.append(f"bedrooms {got}, expected {expect['bedrooms']}")
    if "price_max" in expect and filters.price_inr.max != expect["price_max"]:
        problems.append(f"price max {filters.price_inr.max}, expected {expect['price_max']}")
    if "resale" in expect and filters.resale != expect["resale"]:
        problems.append(f"resale {filters.resale}, expected {expect['resale']}")
    if "amenities" in expect:
        got_amenities = sorted(filters.amenities + filters.relaxed_amenities)
        if got_amenities != sorted(expect["amenities"]):
            problems.append(f"amenities {got_amenities}, expected {expect['amenities']}")
    if "group_by" in expect and filters.group_by != expect["group_by"]:
        problems.append(f"group_by {filters.group_by!r}, expected {expect['group_by']!r}")
    if "sort_by" in expect and filters.sort_by != expect["sort_by"]:
        problems.append(f"sort_by {filters.sort_by!r}, expected {expect['sort_by']!r}")
    for key in expect.get("localities_include", []):
        if key not in {loc.locality_key for loc in filters.localities}:
            problems.append(f"locality {key!r} not resolved")
    return problems


def check_numbers(truth: Truth, stats: StatsResult | None) -> list[str]:
    if stats is None:
        return ["no statistics returned"]
    s = stats.overall
    problems = []
    if s.count != truth.count:
        problems.append(f"count {s.count}, truth {truth.count}")
    if truth.median_price is not None and s.price_median != round(truth.median_price):
        problems.append(f"median {s.price_median}, truth {round(truth.median_price)}")
    if truth.mean_price is not None and s.price_mean != round(truth.mean_price):
        problems.append(f"mean {s.price_mean}, truth {round(truth.mean_price)}")
    return problems


CHECK_VALUE = {
    "mean_price": ("mean_price", True),
    "median_price": ("median_price", True),
    "min_price": ("min_price", True),
    "count": ("count", False),
    "mean_pps": ("mean_pps", False),
    "median_area": ("median_area", False),
}
