"""Ingest CLI.

    python -m app.ingest build-db            # raw CSVs -> clean -> data/processed/<dataset>.sqlite
    python -m app.ingest index --dry-run     # connect read-only, show what would be written
    python -m app.ingest index --pilot 200   # 200 listings as a pilot version
    python -m app.ingest index               # full load, verify the count, make it live
    python -m app.ingest index --reuse-vectors path:../data/processed/qdrant_local
                                             # copy vectors from a local Qdrant store instead
                                             # of embedding again (same data + model only)

`build-db` is offline and deterministic. `index` reads the SQLite file, so the vectors always
match the statistics exactly. The target store is VECTOR_STORE (qdrant | weaviate); settings
come from env / backend/.env.
"""

import argparse
import asyncio
import dataclasses
import json
import logging
import sys
import time

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.datasets import DATASETS
from app.ingest.clean import clean, dataset_version
from app.ingest.documents import listing_text
from app.ingest.indexer import index_listings
from app.ingest.stats_db import build_stats_db, read_listings, read_meta
from app.providers.embeddings import FastEmbedEmbedder
from app.providers.vector_factory import make_vector_store
from app.providers.vectorstore import (
    ListingVectorStore,
    QdrantListingStore,
    make_client,
    versioned_name,
)

logger = logging.getLogger("app.ingest")


def _embedder(settings: Settings) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(
        settings.embedding_model,
        settings.embedding_dimension,
        cache_dir=settings.embedding_cache_dir,
        threads=settings.embedding_threads,
    )


def cmd_build_db(settings: Settings) -> int:
    loader = DATASETS[settings.dataset]
    loaded = loader(settings.raw_dir)
    listings, report = clean(loaded.rows)
    fingerprint = loaded.fingerprint()
    version = dataset_version(fingerprint)
    build_stats_db(
        listings,
        settings.stats_db_path,
        dataset=loaded.dataset,
        dataset_version=version,
        source_fingerprint=fingerprint,
        report=report,
    )
    print(
        json.dumps(
            {
                "stats_db": str(settings.stats_db_path),
                "dataset_version": version,
                **report.as_dict(),
            },
            indent=2,
        )
    )
    return 0


async def _reusable_vectors(source: str, expected_version: str) -> dict[str, list[float]]:
    """Vectors from a local Qdrant store, only if it holds exactly this data + model."""
    store = QdrantListingStore(make_client(source, None), expected_version.split("__")[0])
    try:
        live = await store.live_version()
        if live != expected_version:
            raise SystemExit(
                f"--reuse-vectors: source holds {live!r}, not {expected_version!r} "
                "(different data or embedding model); refusing to mix vectors"
            )
        return await store.all_vectors()
    finally:
        await store.close()


def _describe_store(settings: Settings) -> str:
    """Where we would write, without printing credentials or full hostnames."""
    if settings.vector_store == "weaviate":
        host = (settings.weaviate_url or "").split("://", 1)[-1].split("/", 1)[0]
        region = ".".join(host.split(".")[2:4]) if host.count(".") >= 4 else "?"
        return f"Weaviate Cloud ({region}), collection {settings.weaviate_collection}"
    url = settings.qdrant_url
    if not url:
        return "Qdrant: QDRANT_URL not set"
    if url == ":memory:" or url.startswith("path:"):
        return f"Qdrant {url}"
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    return f"Qdrant remote ({'Qdrant Cloud' if host.endswith('cloud.qdrant.io') else host})"


async def cmd_index(
    settings: Settings,
    *,
    dry_run: bool,
    pilot: int | None,
    force: bool,
    reuse_vectors: str | None,
) -> int:
    meta = read_meta(settings.stats_db_path)
    listings = read_listings(settings.stats_db_path)
    if pilot:
        listings = listings[:pilot]
    embedder = _embedder(settings)
    version = versioned_name(settings.index_namespace, meta["dataset_version"], embedder.model_name)

    vectors = await _reusable_vectors(reuse_vectors, version) if reuse_vectors else None
    store: ListingVectorStore = await make_vector_store(settings)
    try:
        if dry_run:
            started = time.perf_counter()
            sample = await embedder.embed_documents([listing_text(x) for x in listings[:32]])
            report = {
                "dry_run": True,
                "target": _describe_store(settings),
                "live_version_now": await store.live_version(),
                "live_count_now": await store.live_count(),
                "would_write_version": version + ("__pilot" if pilot else ""),
                "listings": len(listings),
                "reusable_vectors": len(vectors) if vectors is not None else None,
                "embedding_model": embedder.model_name,
                "vector_dims": len(sample[0]),
                "seconds_for_32_embeddings": round(time.perf_counter() - started, 2),
                "sample_text": listing_text(listings[0]),
            }
            print(json.dumps(report, indent=2))
            return 0
        result = await index_listings(
            listings,
            store=store,
            embedder=embedder,
            dataset_version=meta["dataset_version"],
            pilot=bool(pilot),
            force=force,
            vectors=vectors,
        )
    finally:
        await store.close()
    print(json.dumps(dataclasses.asdict(result), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.ingest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build-db", help="raw files -> cleaned SQLite stats database")
    index = sub.add_parser("index", help="SQLite -> embeddings -> vector store")
    index.add_argument("--dry-run", action="store_true", help="write nothing; embed one batch")
    index.add_argument("--pilot", type=int, metavar="N", help="load N listings as a pilot")
    index.add_argument("--force", action="store_true", help="rebuild even if up to date")
    index.add_argument(
        "--reuse-vectors", metavar="QDRANT_URL", help="copy vectors from a Qdrant store"
    )
    sub.add_parser("download-model", help="fetch the embedding model into the cache (Docker)")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)
    if args.command == "build-db":
        return cmd_build_db(settings)
    if args.command == "download-model":
        _embedder(settings).warmup()
        return 0
    return asyncio.run(
        cmd_index(
            settings,
            dry_run=args.dry_run,
            pilot=args.pilot,
            force=args.force,
            reuse_vectors=args.reuse_vectors,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
