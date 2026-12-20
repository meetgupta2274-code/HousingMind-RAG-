"""Dataset adapters: each turns one source's raw files into `RawListing` rows.

To add a dataset, write a module with a `load(raw_dir) -> LoadResult` and register it in
`DATASETS`. Cleaning, storage and indexing do not change.
"""

from collections.abc import Callable
from pathlib import Path

from app.datasets import metro_india
from app.datasets.base import LoadResult

DATASETS: dict[str, Callable[[Path], LoadResult]] = {
    metro_india.NAME: metro_india.load,
}
