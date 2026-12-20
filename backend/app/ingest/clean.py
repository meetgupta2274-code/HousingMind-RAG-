"""Cleaning rules. Each rule is documented, counted in the report, and versioned.

Bump CLEANING_VERSION whenever a rule changes: the dataset version (and so the
Qdrant collection name) changes with it, and the new data is built side by side.

Rules (v1):
1. Locality: trim and collapse spaces. Rows without a locality are dropped.
2. Plausibility bounds (a row failing any is dropped, counted under the first failing rule):
     price >= Rs 1 lakh; 150 <= area <= 20,000 sq ft; 1 <= bedrooms <= 10;
     Rs 1,000 <= price per sq ft <= Rs 1,50,000  (outside this the price or the area is a typo,
     e.g. a 785 sq ft 1 BHK for Rs 17.5 crore).
3. Locality spelling: within a city, variants that differ only by case or spacing are shown with
   their most common spelling ("KASHELI" -> "Kasheli").
4. Duplicates: same city, locality, price, area and bedrooms = the same listing posted again.
   The copy that states the most amenities is kept.
"""

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from app.datasets.base import RawListing
from app.domain.listing import Listing

CLEANING_VERSION = 1

MIN_PRICE_INR = 100_000
MIN_AREA_SQFT, MAX_AREA_SQFT = 150, 20_000
MIN_BEDROOMS, MAX_BEDROOMS = 1, 10
MIN_PRICE_PER_SQFT, MAX_PRICE_PER_SQFT = 1_000, 150_000

_SPACES = re.compile(r"\s+")


@dataclass
class CleaningReport:
    input_rows: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    duplicates_removed: int = 0
    localities_respelled: int = 0
    output_rows: int = 0
    rows_per_city: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "cleaning_version": CLEANING_VERSION,
            "input_rows": self.input_rows,
            "dropped": dict(sorted(self.dropped.items())),
            "duplicates_removed": self.duplicates_removed,
            "localities_respelled": self.localities_respelled,
            "output_rows": self.output_rows,
            "rows_per_city": self.rows_per_city,
        }


def normalise_spaces(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def locality_key(text: str) -> str:
    return normalise_spaces(text).lower()


def _rejection(row: RawListing, locality: str) -> str | None:
    if not locality:
        return "missing_locality"
    if row.price_inr < MIN_PRICE_INR:
        return "price_too_low"
    if not MIN_AREA_SQFT <= row.area_sqft <= MAX_AREA_SQFT:
        return "area_out_of_range"
    if not MIN_BEDROOMS <= row.bedrooms <= MAX_BEDROOMS:
        return "bedrooms_out_of_range"
    price_per_sqft = row.price_inr / row.area_sqft
    if price_per_sqft < MIN_PRICE_PER_SQFT:
        return "price_per_sqft_too_low"
    if price_per_sqft > MAX_PRICE_PER_SQFT:
        return "price_per_sqft_too_high"
    return None


def dataset_version(source_fingerprint: str) -> str:
    """Changes when the raw files or the cleaning rules change."""
    raw = f"{source_fingerprint}|cleaning-v{CLEANING_VERSION}".encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def make_listing_id(city: str, key: str, price: int, area: int, bedrooms: int) -> str:
    raw = f"{city}|{key}|{price}|{area}|{bedrooms}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def clean(rows: list[RawListing]) -> tuple[list[Listing], CleaningReport]:
    report = CleaningReport(input_rows=len(rows))

    # rules 1 + 2
    kept: list[tuple[RawListing, str]] = []
    for row in rows:
        locality = normalise_spaces(row.locality)
        reason = _rejection(row, locality)
        if reason:
            report.dropped[reason] += 1
        else:
            kept.append((row, locality))

    # rule 3: most common spelling per (city, key); ties -> alphabetical, so output is stable
    spellings: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row, locality in kept:
        spellings[(row.city, locality.lower())][locality] += 1
    canonical = {
        group: min(counter, key=lambda s: (-counter[s], s)) for group, counter in spellings.items()
    }
    report.localities_respelled = sum(
        1 for row, locality in kept if canonical[(row.city, locality.lower())] != locality
    )

    # rule 4: dedupe, keep the copy with the most stated amenities (first one on a tie)
    best: dict[tuple[str, str, int, int, int], RawListing] = {}
    for row, locality in kept:
        key = (row.city, locality.lower(), row.price_inr, row.area_sqft, row.bedrooms)
        current = best.get(key)
        if current is None or len(row.amenities) > len(current.amenities):
            best[key] = row
    report.duplicates_removed = len(kept) - len(best)

    listings = [
        Listing(
            listing_id=make_listing_id(*key),
            city=row.city,
            locality=canonical[(key[0], key[1])],
            locality_key=key[1],
            price_inr=row.price_inr,
            area_sqft=row.area_sqft,
            bedrooms=row.bedrooms,
            resale=row.resale,
            amenities=dict(row.amenities),
        )
        for key, row in best.items()
    ]
    listings.sort(key=lambda listing: (listing.city, listing.locality_key, listing.listing_id))

    report.output_rows = len(listings)
    report.rows_per_city = dict(sorted(Counter(item.city for item in listings).items()))
    return listings, report
