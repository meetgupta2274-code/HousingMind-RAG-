"""Embed listings and load them into the configured vector store.

Qdrant builds a new versioned collection and switches its alias (zero downtime). Weaviate's
free tier has one collection, so its data is replaced in place. Either way the store records
the data version, so /ready can check that the index matches the stats DB.
"""

import logging
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from app.domain.listing import Listing
from app.ingest.documents import listing_payload
from app.providers.embeddings import Embedder
from app.providers.vectorstore import ListingVectorStore, VectorPoint, versioned_name

logger = logging.getLogger(__name__)

POINT_NAMESPACE = uuid.UUID("6f1c2a52-5b7e-4c55-9f0a-3d1f7e1a9b10")  # fixed: ids stay stable


def point_id(listing_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, listing_id))


@dataclass(frozen=True, slots=True)
class IndexResult:
    collection: str  # target written (Qdrant: versioned collection; Weaviate: the collection)
    version: str  # versioned name of the data written
    points: int
    switched: bool
    previous: str | None
    deleted: list[str]
    skipped: bool = False
    reused_vectors: int = 0


async def index_listings(
    listings: list[Listing],
    *,
    store: ListingVectorStore,
    embedder: Embedder,
    dataset_version: str,
    batch_size: int = 256,
    pilot: bool = False,
    force: bool = False,
    vectors: Mapping[str, list[float]] | None = None,
) -> IndexResult:
    """Load all listings, verify the count, then make them live.

    pilot=True writes a pilot version (Qdrant: a separate collection; the live alias is never
    moved). `vectors` (listing_id -> vector) reuses embeddings made earlier with the SAME model,
    so a new store can be filled without embedding again.
    """
    version = versioned_name(store.namespace, dataset_version, embedder.model_name)
    if not pilot and not force and await store.live_version() == version:
        current = await store.live_count()
        if current == len(listings):
            logger.info("index already up to date", extra={"version": version, "points": current})
            return IndexResult(
                version, version, current, switched=False, previous=version, deleted=[],
                skipped=True,
            )  # fmt: skip

    target = await store.prepare(version, embedder.dimension, pilot)
    started = time.perf_counter()
    reused = 0
    for start in range(0, len(listings), batch_size):
        batch = listings[start : start + batch_size]
        payloads = [listing_payload(item) for item in batch]
        known = vectors or {}
        missing = [i for i, item in enumerate(batch) if item.listing_id not in known]
        embedded = (
            await embedder.embed_documents([payloads[i]["text"] for i in missing])
            if missing
            else []
        )
        fresh = dict(zip(missing, embedded, strict=True))
        reused += len(batch) - len(missing)
        batch_vectors = [fresh[i] if i in fresh else known[item.listing_id]
                         for i, item in enumerate(batch)]  # fmt: skip
        for vector in batch_vectors:
            if len(vector) != embedder.dimension:
                raise RuntimeError(f"vector has {len(vector)} dims, expected {embedder.dimension}")
        await store.upsert(
            target,
            [
                VectorPoint(id=point_id(item.listing_id), vector=vector, payload=payload)
                for item, vector, payload in zip(batch, batch_vectors, payloads, strict=True)
            ],
        )
        logger.info(
            "indexed batch",
            extra={
                "done": start + len(batch),
                "total": len(listings),
                "elapsed_s": round(time.perf_counter() - started, 1),
            },
        )

    stored = await store.target_count(target)
    if stored != len(listings):
        raise RuntimeError(f"{target} holds {stored} points, expected {len(listings)}; not live")

    if pilot:
        return IndexResult(target, version, stored, False, None, [], reused_vectors=reused)
    previous, deleted = await store.activate(target)
    return IndexResult(target, version, stored, True, previous, deleted, reused_vectors=reused)
