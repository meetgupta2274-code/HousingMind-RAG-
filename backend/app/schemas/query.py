"""Models for the query pipeline: the plan read from a question, and what the API returns."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Intent = Literal["statistics", "listings", "both", "out_of_scope"]
GroupBy = Literal["none", "city", "locality", "bedrooms"]
SortBy = Literal[
    "relevance",
    "price_low",
    "price_high",
    "price_per_sqft_low",
    "price_per_sqft_high",
    "area_large",
]


class NumRange(BaseModel):
    min: int | None = Field(default=None, ge=0)
    max: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "NumRange":
        if self.min is not None and self.max is not None and self.min > self.max:
            self.min, self.max = self.max, self.min
        return self

    @property
    def is_set(self) -> bool:
        return self.min is not None or self.max is not None


class QueryFilters(BaseModel):
    cities: list[str] = Field(default_factory=list)
    localities: list[str] = Field(default_factory=list)  # as the user wrote them
    bedrooms: NumRange = Field(default_factory=NumRange)
    price_inr: NumRange = Field(default_factory=NumRange)
    area_sqft: NumRange = Field(default_factory=NumRange)
    resale: bool | None = None
    amenities: list[str] = Field(default_factory=list)  # keys of app.domain.listing.AMENITIES


class QueryPlan(BaseModel):
    intent: Intent
    filters: QueryFilters = Field(default_factory=QueryFilters)
    group_by: GroupBy = "none"
    sort_by: SortBy = "relevance"
    search_text: str = ""  # short phrase used for semantic search
    unsupported_places: list[str] = Field(default_factory=list)  # e.g. "Pune"
    source: Literal["llm", "rules"] = "rules"


class ResolvedLocality(BaseModel):
    city: str
    locality: str
    locality_key: str


# ---------- results ----------


class Summary(BaseModel):
    """Exact figures over every matching listing (not a sample)."""

    count: int
    price_mean: int | None = None
    price_median: int | None = None
    price_p25: int | None = None
    price_p75: int | None = None
    price_min: int | None = None
    price_max: int | None = None
    price_per_sqft_mean: int | None = None
    price_per_sqft_median: int | None = None
    area_median: int | None = None


class GroupSummary(Summary):
    group: str


class StatsResult(BaseModel):
    overall: Summary
    group_by: GroupBy = "none"
    groups: list[GroupSummary] = Field(default_factory=list)
    groups_total: int = 0  # groups before the top-N cut
    amenity_coverage: dict[str, int] = Field(default_factory=dict)  # listings stating it at all


class SourceListing(BaseModel):
    ref: int  # [1], [2] ... as cited in the answer
    listing_id: str
    city: str
    locality: str
    bedrooms: int
    area_sqft: int
    price_inr: int
    price_per_sqft: int
    resale: bool
    amenities: list[str]
    score: float | None = None


class AppliedFilters(BaseModel):
    """What the system actually searched with, shown to the user for transparency."""

    intent: Intent
    cities: list[str]
    localities: list[ResolvedLocality]
    unmatched_localities: list[str]
    bedrooms: NumRange
    price_inr: NumRange
    area_sqft: NumRange
    resale: bool | None
    amenities: list[str]
    # amenities dropped because no matching listing states them at all (yes or no)
    relaxed_amenities: list[str] = Field(default_factory=list)
    group_by: GroupBy
    sort_by: SortBy
    unsupported_places: list[str]
    parser: Literal["llm", "rules"]


# ---------- API ----------


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Timings(BaseModel):
    parse_ms: float = 0
    stats_ms: float = 0
    retrieval_ms: float = 0
    answer_ms: float = 0
    total_ms: float = 0


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class QueryResponse(BaseModel):
    answer: str
    filters: AppliedFilters
    stats: StatsResult | None
    sources: list[SourceListing]
    timings: Timings
    usage: TokenUsage
    request_id: str


class CityInfo(BaseModel):
    name: str
    listings: int


class AmenityInfo(BaseModel):
    key: str
    label: str


class MetaResponse(BaseModel):
    dataset: str
    dataset_version: str
    data_year: int
    listings: int
    cities: list[CityInfo]
    amenities: list[AmenityInfo]
    source: str
    license: str
    example_questions: list[str]
