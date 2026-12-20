"""In-memory LRU cache of finished answers.

The data is static between re-indexes, so the same question always has the same answer.
Caching saves LLM quota (the example questions on the welcome screen get clicked a lot) and
answers repeats instantly. The key includes the dataset version, so a re-index never serves
an old answer.
"""

import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

_PUNCT = re.compile(r"[\s?!.,;:]+")


def normalise_question(question: str) -> str:
    """'What is the price of a 2 BHK in Chennai?' == 'what is the price of a 2 bhk in chennai'"""
    return _PUNCT.sub(" ", question.lower()).strip()


@dataclass(frozen=True, slots=True)
class CachedAnswer:
    filters: Any
    stats: Any
    sources: Any
    text: str
    done: dict[str, Any]


class AnswerCache:
    def __init__(self, max_entries: int, ttl_s: float, version: str) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.version = version
        self._items: OrderedDict[str, tuple[float, CachedAnswer]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.ttl_s > 0

    def _key(self, question: str) -> str:
        return f"{self.version}:{normalise_question(question)}"

    def get(self, question: str, now: float | None = None) -> CachedAnswer | None:
        if not self.enabled:
            return None
        now = time.monotonic() if now is None else now
        key = self._key(question)
        item = self._items.get(key)
        if item is None or item[0] < now:
            if item is not None:
                del self._items[key]
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return item[1]

    def put(self, question: str, answer: CachedAnswer, now: float | None = None) -> None:
        if not self.enabled:
            return
        now = time.monotonic() if now is None else now
        key = self._key(question)
        self._items[key] = (now + self.ttl_s, answer)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
