"""GET /api/v1/meta: what the data covers, for the UI (cities, counts, amenities, examples)."""

from fastapi import APIRouter, Request, Response

from app.api.v1.query import get_pipeline
from app.domain.listing import AMENITIES
from app.schemas.query import AmenityInfo, CityInfo, MetaResponse

router = APIRouter(tags=["meta"])

DATA_YEAR = 2020
SOURCE = "Housing Prices in Metropolitan Areas of India (Kaggle, ruchi798)"
LICENSE = "CC0: Public Domain"
EXAMPLES = [
    "What is the median price of a 2 BHK in Chennai?",
    "Which localities in Hyderabad have the cheapest 3 BHK homes?",
    "Show 3 BHK flats with a swimming pool in Powai under 3 crore",
    "Compare price per sq ft across all cities",
    "Cheapest resale 2 BHK in Salt Lake, Kolkata",
    "How many listings in Whitefield have a gym?",
]


@router.get("/meta", response_model=MetaResponse)
async def meta(request: Request, response: Response) -> MetaResponse:
    catalog = get_pipeline(request).catalog
    response.headers["Cache-Control"] = "public, max-age=300"
    return MetaResponse(
        dataset=catalog.meta.get("dataset", "?"),
        dataset_version=catalog.meta.get("dataset_version", "?"),
        data_year=DATA_YEAR,
        listings=sum(catalog.cities.values()),
        cities=[CityInfo(name=name, listings=count) for name, count in catalog.cities.items()],
        amenities=[AmenityInfo(key=key, label=label) for key, label in AMENITIES.items()],
        source=SOURCE,
        license=LICENSE,
        example_questions=EXAMPLES,
    )
