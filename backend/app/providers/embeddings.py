"""Text embeddings.

Default: fastembed (ONNX, runs in-process on CPU). No API key, no rate limit, no network call
per question once the model is cached (the Docker image bakes it in).
"""

import asyncio
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fastembed import TextEmbedding


class Embedder(Protocol):
    model_name: str
    dimension: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Loads the ONNX model lazily on first use, then reuses it (thread-safe)."""

    def __init__(
        self,
        model_name: str,
        dimension: int,
        cache_dir: Path | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._cache_dir = cache_dir
        self._threads = threads
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> "TextEmbedding":
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding  # heavy import, only when needed

                    self._model = TextEmbedding(
                        model_name=self.model_name,
                        cache_dir=str(self._cache_dir) if self._cache_dir else None,
                        threads=self._threads,
                    )
        return self._model

    def warmup(self) -> None:
        self._get_model()

    def _check(self, vectors: list[list[float]]) -> list[list[float]]:
        for vector in vectors:
            if len(vector) != self.dimension:
                raise RuntimeError(
                    f"{self.model_name} returned {len(vector)} dims, expected {self.dimension}"
                )
        return vectors

    def _embed_documents_sync(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._get_model()
        return self._check([v.tolist() for v in model.passage_embed(list(texts))])

    def _embed_query_sync(self, text: str) -> list[float]:
        model = self._get_model()
        return self._check([v.tolist() for v in model.query_embed([text])])[0]

    # CPU-bound work runs in a thread so the event loop keeps serving other requests.
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_documents_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_query_sync, text)
