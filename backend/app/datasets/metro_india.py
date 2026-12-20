"""Adapter for "Housing Prices in Metropolitan Areas of India" (Kaggle: ruchi798, CC0).

Layout: one CSV per city (Bangalore.csv, ...), 40 identical columns.
Amenity columns hold 1 = yes, 0 = no, 9 = not stated by the listing.
"""

import csv
from pathlib import Path
from typing import Final

from app.datasets.base import DatasetFormatError, LoadResult, RawListing

NAME: Final = "metro_india"

CITY_FILES: Final[dict[str, str]] = {
    "Bangalore.csv": "Bangalore",
    "Chennai.csv": "Chennai",
    "Delhi.csv": "Delhi",
    "Hyderabad.csv": "Hyderabad",
    "Kolkata.csv": "Kolkata",
    "Mumbai.csv": "Mumbai",
}

CORE_COLUMNS: Final = ["Price", "Area", "Location", "No. of Bedrooms", "Resale"]

# source column -> domain amenity key (see app.domain.listing.AMENITIES)
AMENITY_COLUMNS: Final[dict[str, str]] = {
    "MaintenanceStaff": "maintenance_staff",
    "Gymnasium": "gym",
    "SwimmingPool": "swimming_pool",
    "LandscapedGardens": "landscaped_gardens",
    "JoggingTrack": "jogging_track",
    "RainWaterHarvesting": "rainwater_harvesting",
    "IndoorGames": "indoor_games",
    "ShoppingMall": "shopping_mall",
    "Intercom": "intercom",
    "SportsFacility": "sports_facility",
    "ATM": "atm",
    "ClubHouse": "clubhouse",
    "School": "school",
    "24X7Security": "security_24x7",
    "PowerBackup": "power_backup",
    "CarParking": "car_parking",
    "StaffQuarter": "staff_quarters",
    "Cafeteria": "cafeteria",
    "MultipurposeRoom": "multipurpose_room",
    "Hospital": "hospital",
    "WashingMachine": "washing_machine",
    "Gasconnection": "gas_connection",
    "AC": "air_conditioning",
    "Wifi": "wifi",
    "Children'splayarea": "childrens_play_area",
    "LiftAvailable": "lift",
    "BED": "bed",
    "VaastuCompliant": "vaastu_compliant",
    "Microwave": "microwave",
    "GolfCourse": "golf_course",
    "TV": "tv",
    "DiningTable": "dining_table",
    "Sofa": "sofa",
    "Wardrobe": "wardrobe",
    "Refrigerator": "refrigerator",
}

EXPECTED_HEADER: Final = CORE_COLUMNS + list(AMENITY_COLUMNS)
UNKNOWN: Final = "9"


def _int(value: str, column: str, where: str) -> int:
    try:
        return int(value.strip())
    except ValueError:
        raise DatasetFormatError(
            f"{where}: column '{column}' is not a whole number: {value!r}"
        ) from None


def _flag(value: str, column: str, where: str) -> bool | None:
    value = value.strip()
    if value == UNKNOWN:
        return None
    if value in ("0", "1"):
        return value == "1"
    raise DatasetFormatError(f"{where}: column '{column}' must be 0, 1 or 9, got {value!r}")


def _load_file(path: Path, city: str) -> list[RawListing]:
    rows: list[RawListing] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:  # -sig: tolerate a BOM
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != EXPECTED_HEADER:
            raise DatasetFormatError(
                f"{path.name}: unexpected header. Expected {len(EXPECTED_HEADER)} known columns, "
                f"got {header!r}"
            )
        for number, record in enumerate(reader, start=1):
            where = f"{path.name} row {number}"
            if len(record) != len(header):
                raise DatasetFormatError(f"{where}: {len(record)} fields, expected {len(header)}")
            cell = dict(zip(header, record, strict=True))
            resale = _flag(cell["Resale"], "Resale", where)
            if resale is None:
                raise DatasetFormatError(f"{where}: Resale must be 0 or 1")
            amenities: dict[str, bool] = {}
            for column, key in AMENITY_COLUMNS.items():
                known = _flag(cell[column], column, where)
                if known is not None:
                    amenities[key] = known
            rows.append(
                RawListing(
                    source_file=path.name,
                    source_row=number,
                    city=city,
                    locality=cell["Location"],
                    price_inr=_int(cell["Price"], "Price", where),
                    area_sqft=_int(cell["Area"], "Area", where),
                    bedrooms=_int(cell["No. of Bedrooms"], "No. of Bedrooms", where),
                    resale=resale,
                    amenities=amenities,
                )
            )
    return rows


def load(raw_dir: Path) -> LoadResult:
    missing = [name for name in CITY_FILES if not (raw_dir / name).is_file()]
    if missing:
        raise DatasetFormatError(f"{raw_dir}: missing files {missing}")
    files = [raw_dir / name for name in CITY_FILES]
    rows: list[RawListing] = []
    for path in files:
        rows.extend(_load_file(path, CITY_FILES[path.name]))
    return LoadResult(dataset=NAME, rows=rows, files=files)
