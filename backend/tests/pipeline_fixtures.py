"""A small, known dataset and fake providers for pipeline and API tests."""

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from app.domain.listing import Listing
from app.ingest.clean import clean
from app.ingest.stats_db import build_stats_db
from app.providers.llm import LLMError, Message, StreamResult, Usage
from tests.ingest_fixtures import raw


def sample_listings() -> list[Listing]:
    rows = [
        # Mumbai / Powai: 3 x 3 BHK, amenities never stated
        raw(city="Mumbai", locality="Powai", bedrooms=3, price=20_000_000, area=1200, row=1),
        raw(city="Mumbai", locality="Powai", bedrooms=3, price=30_000_000, area=1500, row=2),
        raw(city="Mumbai", locality="Powai", bedrooms=3, price=40_000_000, area=1600, row=3),
        raw(city="Mumbai", locality="Powai", bedrooms=2, price=15_000_000, area=900, row=4),
        # Mumbai / Andheri West: gym stated
        raw(city="Mumbai", locality="Andheri West", bedrooms=2, price=18_000_000, area=950,
            amenities={"gym": True, "lift": True}, row=5),
        raw(city="Mumbai", locality="Andheri West", bedrooms=2, price=16_000_000, area=900,
            amenities={"gym": False, "lift": True}, row=6),
        # Kolkata / Salt Lake City
        raw(city="Kolkata", locality="Salt Lake City", bedrooms=2, price=4_000_000, area=900,
            resale=True, row=7),
        raw(city="Kolkata", locality="Salt Lake City", bedrooms=2, price=5_000_000, area=1000,
            resale=True, row=8),
        raw(city="Kolkata", locality="Salt Lake City", bedrooms=3, price=7_000_000, area=1300,
            row=9),
        # Delhi NCR
        raw(city="Delhi", locality="Sector 49 Gurgaon", bedrooms=3, price=12_000_000, area=1600,
            row=10),
        raw(city="Delhi", locality="Saket", bedrooms=2, price=14_000_000, area=1000, row=11),
        raw(city="Bangalore", locality="Whitefield", bedrooms=2, price=7_500_000, area=1100,
            row=12),
        raw(city="Bangalore", locality="Whitefield Hope Farm Junction", bedrooms=3,
            price=9_000_000, area=1400, row=13),
    ]  # fmt: skip
    listings, _ = clean(rows)
    return listings


def build_sample_db(path: Path) -> Path:
    _, report = clean([])  # report shape only
    build_stats_db(
        sample_listings(),
        path,
        dataset="metro_india",
        dataset_version="testv1",
        source_fingerprint="f",
        report=report,
    )
    return path


class FakeLLM:
    """Returns a preset plan (or fails) and streams preset tokens. Records what it was sent."""

    def __init__(
        self,
        plan: dict[str, Any] | None = None,
        tokens: Sequence[str] = ("The answer", " is here."),
        fail_json: Exception | None = None,
        fail_stream: Exception | None = None,
    ) -> None:
        self.plan = plan
        self.tokens = tokens
        self.fail_json = fail_json
        self.fail_stream = fail_stream
        self.json_calls: list[Sequence[Message]] = []
        self.stream_calls: list[Sequence[Message]] = []

    async def complete_json(
        self, messages: Sequence[Message], schema: dict[str, Any], schema_name: str
    ) -> tuple[dict[str, Any], Usage]:
        self.json_calls.append(messages)
        if self.fail_json:
            raise self.fail_json
        if self.plan is None:
            raise LLMError("no plan configured")
        return self.plan, Usage(prompt_tokens=100, completion_tokens=20)

    async def stream(self, messages: Sequence[Message], result: StreamResult) -> AsyncIterator[str]:
        self.stream_calls.append(messages)
        if self.fail_stream:
            raise self.fail_stream
        for token in self.tokens:
            yield token
        result.usage.add(500, len(self.tokens))
        result.finish_reason = "stop"


def llm_plan(**overrides: Any) -> dict[str, Any]:
    """A complete plan dict as the LLM would return it, with overrides."""
    empty = {"min": None, "max": None}
    plan: dict[str, Any] = {
        "intent": "both",
        "cities": [],
        "localities": [],
        "bedrooms": dict(empty),
        "price_inr": dict(empty),
        "area_sqft": dict(empty),
        "resale": None,
        "amenities": [],
        "group_by": "none",
        "sort_by": "relevance",
        "search_text": "a home",
        "unsupported_places": [],
    }
    plan.update(overrides)
    return plan
