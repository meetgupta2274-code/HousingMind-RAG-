from pathlib import Path

import pytest

from app.datasets import metro_india
from app.datasets.base import DatasetFormatError
from app.ingest.clean import clean, dataset_version, make_listing_id
from tests.ingest_fixtures import csv_row, raw, write_metro_csvs

# ---------- loading ----------


def test_load_reads_all_cities_and_maps_flags(tmp_path: Path) -> None:
    write_metro_csvs(
        tmp_path,
        {
            "Mumbai": [csv_row(9_500_000, 950, "Andheri", 2, 1, Gymnasium="1", SwimmingPool="0")],
            "Delhi": [csv_row(5_500_000, 900, "Saket", 2)],
        },
    )
    result = metro_india.load(tmp_path)
    assert len(result.rows) == 2
    mumbai = next(r for r in result.rows if r.city == "Mumbai")
    assert mumbai.resale is True
    # 1 -> True, 0 -> False, 9 -> left out (unknown)
    assert mumbai.amenities == {"gym": True, "swimming_pool": False}
    assert len(result.files) == 6


def test_load_rejects_unexpected_header(tmp_path: Path) -> None:
    write_metro_csvs(tmp_path, {})
    (tmp_path / "Chennai.csv").write_text("Price,Area,Somewhere\n1,2,x\n", encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="unexpected header"):
        metro_india.load(tmp_path)


def test_load_rejects_bad_flag_value(tmp_path: Path) -> None:
    write_metro_csvs(tmp_path, {"Kolkata": [csv_row(4_000_000, 800, "Salt Lake", 2, Wifi="7")]})
    with pytest.raises(DatasetFormatError, match="must be 0, 1 or 9"):
        metro_india.load(tmp_path)


def test_load_reports_missing_files(tmp_path: Path) -> None:
    write_metro_csvs(tmp_path, {})
    (tmp_path / "Hyderabad.csv").unlink()
    with pytest.raises(DatasetFormatError, match=r"missing files \['Hyderabad.csv'\]"):
        metro_india.load(tmp_path)


def test_fingerprint_changes_with_content(tmp_path: Path) -> None:
    write_metro_csvs(tmp_path, {"Delhi": [csv_row(5_500_000, 900, "Saket", 2)]})
    first = metro_india.load(tmp_path).fingerprint()
    write_metro_csvs(tmp_path, {"Delhi": [csv_row(5_600_000, 900, "Saket", 2)]})
    assert metro_india.load(tmp_path).fingerprint() != first
    assert dataset_version(first) != dataset_version(first + "x")


def test_fingerprint_ignores_line_endings(tmp_path: Path) -> None:
    # git gives Windows CRLF and Linux LF for the same commit; the version must match
    write_metro_csvs(tmp_path, {"Delhi": [csv_row(5_500_000, 900, "Saket", 2)]})
    lf = metro_india.load(tmp_path).fingerprint()
    for path in tmp_path.glob("*.csv"):
        text = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(text.replace(b"\n", b"\r\n"))
    assert metro_india.load(tmp_path).fingerprint() == lf


# ---------- cleaning ----------


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (raw(locality="   "), "missing_locality"),
        (raw(price=50_000, area=200), "price_too_low"),
        (raw(area=100), "area_out_of_range"),
        (raw(area=25_000, price=100_000_000), "area_out_of_range"),
        (raw(bedrooms=12), "bedrooms_out_of_range"),
        (raw(price=2_000_000, area=2_800), "price_per_sqft_too_low"),  # Rs 714 / sq ft
        (raw(price=175_000_000, area=785), "price_per_sqft_too_high"),  # Rs 2.2 lakh / sq ft
    ],
)
def test_implausible_rows_are_dropped_with_reason(row: object, reason: str) -> None:
    listings, report = clean([row])  # type: ignore[list-item]
    assert listings == []
    assert report.dropped == {reason: 1}


def test_boundary_values_are_kept() -> None:
    rows = [
        raw(price=1_000 * 1_000, area=1_000, locality="A"),  # exactly Rs 1,000 / sq ft
        raw(price=150_000 * 200, area=200, locality="B"),  # exactly Rs 1,50,000 / sq ft
    ]
    listings, report = clean(rows)
    assert len(listings) == 2
    assert not report.dropped


def test_locality_spacing_and_case_are_unified() -> None:
    rows = [
        raw(locality="Kasheli", price=3_000_000, row=1),
        raw(locality="Kasheli", price=3_100_000, row=2),
        raw(locality="KASHELI", price=3_200_000, row=3),
        raw(locality="  N S C  Bose   Road ", price=3_300_000, row=4),
    ]
    listings, report = clean(rows)
    assert sorted({x.locality for x in listings}) == ["Kasheli", "N S C Bose Road"]
    assert {x.locality_key for x in listings} == {"kasheli", "n s c bose road"}
    assert report.localities_respelled == 1


def test_same_locality_name_in_two_cities_stays_separate() -> None:
    listings, _ = clean([raw(city="Delhi", locality="Saket"), raw(city="Mumbai", locality="Saket")])
    assert len(listings) == 2


def test_duplicates_keep_the_copy_with_most_amenities() -> None:
    rows = [
        raw(amenities={"gym": True}, row=1),
        raw(amenities={"gym": True, "lift": True, "wifi": False}, row=2),
        raw(amenities={}, row=3),
    ]
    listings, report = clean(rows)
    assert len(listings) == 1
    assert report.duplicates_removed == 2
    assert listings[0].amenities == {"gym": True, "lift": True, "wifi": False}


def test_listing_id_is_stable_and_case_insensitive_on_locality() -> None:
    first, _ = clean([raw(locality="Andheri West")])
    second, _ = clean([raw(locality="ANDHERI  WEST")])
    assert first[0].listing_id == second[0].listing_id
    assert first[0].listing_id == make_listing_id("Mumbai", "andheri west", 10_000_000, 1000, 2)


def test_report_counts_add_up() -> None:
    rows = [
        raw(locality="A", row=1),
        raw(locality="A", row=2),  # duplicate
        raw(locality="B", area=100, row=3),  # dropped
        raw(city="Delhi", locality="C", row=4),
    ]
    listings, report = clean(rows)
    assert report.input_rows == 4
    total_dropped = sum(report.dropped.values())
    assert report.output_rows == report.input_rows - total_dropped - report.duplicates_removed
    assert report.rows_per_city == {"Delhi": 1, "Mumbai": 1}
    assert len(listings) == report.output_rows
