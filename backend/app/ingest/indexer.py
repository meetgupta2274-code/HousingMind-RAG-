"""Embed listings and load them into Qdrant behind an alias (zero-downtime switch)."""

import logging
import time
import uuid
from dataclasses import dataclass

from app.domain.listing import Listing
from app.ingest.documents import listing_payload
from app.providers.embeddings import Embedder
from app.providers.vectorstore import QdrantListingStore, VectorPoint, versioned_name

logger = logging.getLogger(__name__)

POINT_NAMESPACE = uuid.UUID("6f1c2a52-5b7e-4c55-9f0a-3d1f7e1a9b10")  # fixed: ids stay stable


def point_id(listing_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, listing_id))


@dataclass(frozen=True, slots=True)
class IndexResult:
    collection: str
    points: int
    switched: bool
    previous: str | None
    deleted: list[str]
    skipped: bool = False


async def index_listings(
    listings: list[Listing],
    *,
    store: QdrantListingStore,
    embedder: Embedder,
    dataset_version: str,
    batch_size: int = 256,
    pilot: bool = False,
    force: bool = False,
) -> IndexResult:
    """Build a new versioned collection, verify it, then move the alias to it.

    pilot=True writes to a separate `...__pilot` collection and never moves the alias.
    """
    name = versioned_name(store.alias, dataset_version, embedder.model_name)
    if pilot:
        name += "__pilot"
    elif not force and await store.alias_target() == name:
        current = await store.count()
        if current == len(listings):
            logger.info("index already up to date", extra={"collection": name, "points": current})
            return IndexResult(
                name, current, switched=False, previous=name, deleted=[], skipped=True
            )

    await store.create_collection(name, embedder.dimension)
    started = time.perf_counter()
    for start in range(0, len(listings), batch_size):
        batch = listings[start : start + batch_size]
        payloads = [listing_payload(item) for item in batch]
        vectors = await embedder.embed_documents([p["text"] for p in payloads])
        await store.upsert(
            name,
            [
                VectorPoint(id=point_id(item.listing_id), vector=vector, payload=payload)
                for item, vector, payload in zip(batch, vectors, payloads, strict=True)
            ],
        )
        done = start + len(batch)
        logger.info(
            "indexed batch",
            extra={
                "done": done,
                "total": len(listings),
                "elapsed_s": round(time.perf_counter() - started, 1),
            },
        )

    stored = (await store.client.count(name, exact=True)).count
    if stored != len(listings):
        raise RuntimeError(
            f"{name} holds {stored} points, expected {len(listings)}; alias not moved"
        )

    if pilot:
        return IndexResult(name, stored, switched=False, previous=None, deleted=[])

    previous = await store.switch_alias(name)
    keep = {name} | ({previous} if previous else set())  # keep one version back for rollback
    deleted = await store.delete_old_versions(keep=keep)
    return IndexResult(name, stored, switched=True, previous=previous, deleted=deleted)
