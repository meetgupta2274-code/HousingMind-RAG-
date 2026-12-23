import hashlib
from dataclasses import dataclass, field
from pathlib import Path


class DatasetFormatError(ValueError):
    """The raw files do not look like the dataset we expect. Loading stops."""


@dataclass(frozen=True, slots=True)
class RawListing:
    """One source row after type parsing, before cleaning."""

    source_file: str
    source_row: int  # 1-based data row number in the file (header excluded)
    city: str
    locality: str
    price_inr: int
    area_sqft: int
    bedrooms: int
    resale: bool
    amenities: dict[str, bool] = field(default_factory=dict)  # known values only


@dataclass(frozen=True, slots=True)
class LoadResult:
    dataset: str
    rows: list[RawListing]
    files: list[Path]

    def fingerprint(self) -> str:
        """sha256 over the raw file bytes, so any change in the source data changes it.

        Line endings are normalised to LF first: git checks text files out with CRLF on
        Windows and LF on Linux, and the same data must get the same version everywhere
        (the laptop builds the vector index, CI builds the stats DB in the image).
        """
        digest = hashlib.sha256()
        for path in sorted(self.files, key=lambda p: p.name):
            digest.update(path.name.encode())
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        return digest.hexdigest()
