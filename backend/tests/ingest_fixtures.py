"""Small hand-made inputs for the ingest tests."""

import csv
import hashlib
from collections.abc import Sequence
from pathlib import Path

from app.datasets import metro_india
from app.datasets.base import RawListing

NO_AMENITIES = {column: "9" for column in metro_india.AMENITY_COLUMNS}


def raw(
    *,
    city: str = "Mumbai",
    locality: str = "Andheri",
    price: int = 10_000_000,
    area: int = 1000,
    bedrooms: int = 2,
    resale: bool = False,
    amenities: dict[str, bool] | None = None,
    row: int = 1,
) -> RawListing:
    return RawListing(
        source_file=f"{city}.csv",
        source_row=row,
        city=city,
        locality=locality,
        price_inr=price,
        area_sqft=area,
        bedrooms=bedrooms,
        resale=resale,
        amenities=amenities or {},
    )


def write_metro_csvs(folder: Path, rows_per_city: dict[str, list[dict[str, str]]]) -> None:
    """Write all six city files; cities not given get an empty (header-only) file."""
    folder.mkdir(parents=True, exist_ok=True)
    for file_name, city in metro_india.CITY_FILES.items():
        with (folder / file_name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(metro_india.EXPECTED_HEADER)
            for cells in rows_per_city.get(city, []):
                full = {**NO_AMENITIES, **cells}
                writer.writerow([full[column] for column in metro_india.EXPECTED_HEADER])


def csv_row(
    price: int, area: int, location: str, bedrooms: int, resale: int = 0, **flags: str
) -> dict[str, str]:
    return {
        "Price": str(price),
        "Area": str(area),
        "Location": location,
        "No. of Bedrooms": str(bedrooms),
        "Resale": str(resale),
        **flags,
    }


class FakeEmbedder:
    """Deterministic 8-dim vectors from a hash. Same text -> same vector."""

    model_name = "fake/hash-embedder"
    dimension = 8

    def __init__(self) -> None:
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in digest[: self.dimension]]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
