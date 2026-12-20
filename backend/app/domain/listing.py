"""The one listing model the whole system uses, independent of which dataset it came from."""

from typing import Final

from pydantic import BaseModel, ConfigDict, Field

# Amenity key -> human label. Keys are stable identifiers used in SQLite columns,
# Qdrant payloads and API filters, so never rename one without a migration.
AMENITIES: Final[dict[str, str]] = {
    "maintenance_staff": "maintenance staff",
    "gym": "gym",
    "swimming_pool": "swimming pool",
    "landscaped_gardens": "landscaped gardens",
    "jogging_track": "jogging track",
    "rainwater_harvesting": "rainwater harvesting",
    "indoor_games": "indoor games",
    "shopping_mall": "shopping mall nearby",
    "intercom": "intercom",
    "sports_facility": "sports facility",
    "atm": "ATM",
    "clubhouse": "clubhouse",
    "school": "school nearby",
    "security_24x7": "24x7 security",
    "power_backup": "power backup",
    "car_parking": "car parking",
    "staff_quarters": "staff quarters",
    "cafeteria": "cafeteria",
    "multipurpose_room": "multipurpose room",
    "hospital": "hospital nearby",
    "washing_machine": "washing machine",
    "gas_connection": "gas connection",
    "air_conditioning": "air conditioning",
    "wifi": "wifi",
    "childrens_play_area": "children's play area",
    "lift": "lift",
    "bed": "bed",
    "vaastu_compliant": "vaastu compliant",
    "microwave": "microwave",
    "golf_course": "golf course",
    "tv": "TV",
    "dining_table": "dining table",
    "sofa": "sofa",
    "wardrobe": "wardrobe",
    "refrigerator": "refrigerator",
}


_ROMAN = frozenset({"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"})


def display_locality(name: str) -> str:
    """Capitalise names the source only has in lower case: 'salt lake sec iii' ->
    'Salt Lake Sec III'. Names with any capital letter are kept exactly as written."""
    if name != name.lower():
        return name
    return " ".join(w.upper() if w in _ROMAN else w[:1].upper() + w[1:] for w in name.split(" "))


class Listing(BaseModel):
    """A cleaned, validated property listing. Prices are whole rupees (INR)."""

    model_config = ConfigDict(frozen=True)

    listing_id: str = Field(min_length=16, max_length=16)
    city: str
    locality: str
    locality_key: str  # lower-case, single-spaced; used for matching
    price_inr: int = Field(gt=0)
    area_sqft: int = Field(gt=0)
    bedrooms: int = Field(ge=1, le=10)
    resale: bool
    # Only amenities the source actually states. Missing key = unknown, not "no".
    amenities: dict[str, bool] = Field(default_factory=dict)

    @property
    def price_per_sqft(self) -> int:
        return round(self.price_inr / self.area_sqft)

    @property
    def amenities_present(self) -> list[str]:
        return [key for key, has in self.amenities.items() if has]
