"""Listing -> the text that gets embedded, and the payload stored next to the vector."""

from typing import Any

from app.domain.listing import AMENITIES, Listing


def format_inr(amount: int) -> str:
    """Indian style: 'Rs 85 lakh', 'Rs 1.25 crore'."""
    if amount >= 10_000_000:
        return f"Rs {amount / 10_000_000:.2f}".rstrip("0").rstrip(".") + " crore"
    return f"Rs {amount / 100_000:.1f}".rstrip("0").rstrip(".") + " lakh"


def listing_text(listing: Listing) -> str:
    kind = "resale" if listing.resale else "new"
    parts = [
        f"{listing.bedrooms} BHK {kind} home in {listing.locality}, {listing.city}.",
        f"{listing.area_sqft} sq ft for {format_inr(listing.price_inr)} "
        f"(Rs {listing.price_per_sqft:,} per sq ft).",
    ]
    present = [AMENITIES[key] for key in listing.amenities_present]
    if present:
        parts.append("Amenities: " + ", ".join(present) + ".")
    return " ".join(parts)


def listing_payload(listing: Listing) -> dict[str, Any]:
    """Fields Qdrant filters on (indexed) plus what the API shows as a source."""
    return {
        "listing_id": listing.listing_id,
        "city": listing.city,
        "locality": listing.locality,
        "locality_key": listing.locality_key,
        "price_inr": listing.price_inr,
        "area_sqft": listing.area_sqft,
        "price_per_sqft": listing.price_per_sqft,
        "bedrooms": listing.bedrooms,
        "resale": listing.resale,
        "amenities": listing.amenities_present,
        "text": listing_text(listing),
    }
