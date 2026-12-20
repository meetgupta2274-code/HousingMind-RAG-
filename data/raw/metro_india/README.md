# Data card: metro_india

| | |
|---|---|
| Name | Housing Prices in Metropolitan Areas of India |
| Source | Kaggle, user `ruchi798`: https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india |
| License | CC0: Public Domain |
| Kaggle version | 4, last updated 2020-09-05 |
| Downloaded | 2026-12-20 (archive.zip, 3,298,174 bytes in 6 CSVs) |
| Origin | Scraped property listings (new and resale) from 2020. The site is not named by the author. |

## Files (sha256)

| File | Rows | sha256 |
|---|---:|---|
| Bangalore.csv | 6,207 | `f5761534b2368fce3c85d70eefbb14c284e89ff8ca25c40434db332e8ee51f17` |
| Chennai.csv | 5,014 | `bce0bf94e90f711f81708ff91a173ea0b3054f5d8f8422342e0461ec8a89654a` |
| Delhi.csv | 4,998 | `b3e8f08362503b3f5824ad4a8b4d74fd0f5dffcc7cf0923dd4dfd6a148a51926` |
| Hyderabad.csv | 2,518 | `0eca93d7c19a78c6fbd7cce6d2984895fb3787236c86485cccc6c61e05dcf273` |
| Kolkata.csv | 6,507 | `1d0da80e1453dcf84755309b0196c44235cc0c336723698cdd71ff8ea3a2a31b` |
| Mumbai.csv | 7,719 | `d13fcb98f94684f03836f3cbcec369e2d21881a3fb28bae6daa347f559adc1bc` |
| **Total** | **32,963** | |

## Columns

All six files have the same 40 columns.

- `Price`: listed price in whole rupees (INR). The lowest is Rs 20 lakh.
- `Area`: size in sq ft.
- `Location`: locality name (free text).
- `No. of Bedrooms`: 1 to 9.
- `Resale`: 1 = resale, 0 = new. It is always present.
- 35 amenity columns (`Gymnasium`, `SwimmingPool`, `LiftAvailable`, ...): **1 = yes, 0 = no, 9 = not stated.**

The city comes from the file name. "Delhi" and "Mumbai" are metro regions, so they include places such as Noida and Navi Mumbai localities.

## Known issues and how the pipeline handles them

See `backend/app/ingest/clean.py`, cleaning v1. These are the numbers from the build on 2026-12-20.

| Issue | Size | Handling |
|---|---:|---|
| Same listing posted more than once (same city, locality, price, area and bedrooms) | 4,559 rows | Keep one copy: the one that states the most amenities |
| Impossible price per sq ft (< Rs 1,000 or > Rs 1,50,000), e.g. a 785 sq ft 1 BHK at Rs 17.5 crore | 245 rows | Dropped |
| Locality spelling differs only by case or spaces ("KASHELI" / "Kasheli") | 2 rows | Shown with the most common spelling |
| Amenities "not stated" (9) | 73 % of listings state none (Kolkata 99 %, Mumbai 84 %, Hyderabad 5 %). | Kept as *unknown*, never as "no". Amenity statistics use only listings that state that amenity. |
| Data is from 2020 | all | The UI and the answers say the data is from 2020 listings. |

Result: **28,159 listings**. Bangalore 5,406; Chennai 4,195; Delhi 3,785; Hyderabad 1,803; Kolkata 6,185; Mumbai 6,785.
