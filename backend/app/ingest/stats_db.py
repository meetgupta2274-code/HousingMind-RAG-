"""Build the SQLite file that holds every cleaned listing.

The API reads it (read-only) to compute exact statistics such as counts, medians and ranges,
so numbers never come from the handful of rows a vector search returns.
The file is written to a temp path and swapped in at the end, so a failed build never
leaves a half-written database behind.
"""

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from app.domain.listing import AMENITIES, Listing
from app.ingest.clean import CleaningReport

SCHEMA_VERSION = 1

_AMENITY_COLUMNS = ",\n    ".join(f"{key} INTEGER CHECK ({key} IN (0, 1))" for key in AMENITIES)

_SCHEMA = f"""
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) STRICT;

CREATE TABLE listings (
    listing_id      TEXT PRIMARY KEY,
    city            TEXT NOT NULL,
    locality        TEXT NOT NULL,
    locality_key    TEXT NOT NULL,
    price_inr       INTEGER NOT NULL CHECK (price_inr > 0),
    area_sqft       INTEGER NOT NULL CHECK (area_sqft > 0),
    price_per_sqft  INTEGER NOT NULL,
    bedrooms        INTEGER NOT NULL,
    resale          INTEGER NOT NULL CHECK (resale IN (0, 1)),
    amenities_known INTEGER NOT NULL,
    {_AMENITY_COLUMNS}
) STRICT;

CREATE INDEX ix_listings_city_bedrooms ON listings (city, bedrooms);
CREATE INDEX ix_listings_city_locality ON listings (city, locality_key);
CREATE INDEX ix_listings_price ON listings (price_inr);
"""


def _row(listing: Listing) -> tuple[object, ...]:
    amenity_values = [
        None if key not in listing.amenities else int(listing.amenities[key]) for key in AMENITIES
    ]
    return (
        listing.listing_id,
        listing.city,
        listing.locality,
        listing.locality_key,
        listing.price_inr,
        listing.area_sqft,
        listing.price_per_sqft,
        listing.bedrooms,
        int(listing.resale),
        len(listing.amenities),
        *amenity_values,
    )


def build_stats_db(
    listings: list[Listing],
    path: Path,
    *,
    dataset: str,
    dataset_version: str,
    source_fingerprint: str,
    report: CleaningReport,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)

    columns = 10 + len(AMENITIES)
    insert = f"INSERT INTO listings VALUES ({', '.join('?' * columns)})"  # noqa: S608 - fixed
    meta = {
        "schema_version": str(SCHEMA_VERSION),
        "dataset": dataset,
        "dataset_version": dataset_version,
        "source_fingerprint": source_fingerprint,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "row_count": str(len(listings)),
        "cleaning_report": json.dumps(report.as_dict()),
    }

    connection = sqlite3.connect(tmp)
    try:
        with connection:
            connection.executescript(_SCHEMA)
            connection.executemany(insert, (_row(item) for item in listings))
            connection.executemany("INSERT INTO meta VALUES (?, ?)", meta.items())
        connection.execute("VACUUM")
        (count,) = connection.execute("SELECT COUNT(*) FROM listings").fetchone()
        if count != len(listings):
            raise RuntimeError(f"wrote {count} rows, expected {len(listings)}")
    finally:
        connection.close()
    os.replace(tmp, path)


def connect_read_only(path: Path) -> sqlite3.Connection:
    """Read-only connection. Fails if the file is missing instead of creating an empty one."""
    if not path.is_file():
        raise FileNotFoundError(f"stats database not found: {path} (run the ingest build-db step)")
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)


def read_meta(path: Path) -> dict[str, str]:
    connection = connect_read_only(path)
    try:
        return dict(connection.execute("SELECT key, value FROM meta").fetchall())
    finally:
        connection.close()


def read_listings(path: Path) -> list[Listing]:
    """All listings, in a stable order, rebuilt as domain objects (used by the indexer)."""
    keys = list(AMENITIES)
    connection = connect_read_only(path)
    try:
        base = "listing_id, city, locality, locality_key, price_inr, area_sqft, bedrooms, resale"
        columns = ", ".join([base, *keys])  # fixed, known column names only
        query = f"SELECT {columns} FROM listings ORDER BY listing_id"  # noqa: S608
        cursor = connection.execute(query)
        listings = []
        for row in cursor:
            amenities = {
                key: bool(value)
                for key, value in zip(keys, row[8:], strict=True)
                if value is not None
            }
            listings.append(
                Listing(
                    listing_id=row[0],
                    city=row[1],
                    locality=row[2],
                    locality_key=row[3],
                    price_inr=row[4],
                    area_sqft=row[5],
                    bedrooms=row[6],
                    resale=bool(row[7]),
                    amenities=amenities,
                )
            )
        return listings
    finally:
        connection.close()
