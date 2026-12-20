"""Ingest CLI.

    python -m app.ingest build-db            # raw CSVs -> clean -> data/processed/<dataset>.sqlite
    python -m app.ingest index --dry-run     # show what would be written, embed one batch
    python -m app.ingest index --pilot 200   # 200 listings, separate collection, no alias
    python -m app.ingest index               # full index + atomic alias switch

`build-db` is offline and deterministic. `index` reads the SQLite file, so the vectors always
match the statistics exactly. Settings (QDRANT_URL, ...) come from env / backend/.env.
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
from app.providers.vectorstore import QdrantListingStore, make_client, versioned_name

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


async def cmd_index(settings: Settings, *, dry_run: bool, pilot: int | None, force: bool) -> int:
    meta = read_meta(settings.stats_db_path)
    listings = read_listings(settings.stats_db_path)
    if pilot:
        listings = listings[:pilot]
    embedder = _embedder(settings)
    target = versioned_name(settings.qdrant_alias, meta["dataset_version"], embedder.model_name)

    if dry_run:
        started = time.perf_counter()
        vectors = await embedder.embed_documents([listing_text(x) for x in listings[:32]])
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "listings": len(listings),
                    "dataset_version": meta["dataset_version"],
                    "would_write_collection": target + ("__pilot" if pilot else ""),
                    "alias": settings.qdrant_alias,
                    "qdrant": _describe_target(settings.qdrant_url),
                    "embedding_model": embedder.model_name,
                    "vector_dims": len(vectors[0]),
                    "seconds_for_32_embeddings": round(time.perf_counter() - started, 2),
                    "sample_text": listing_text(listings[0]),
                },
                indent=2,
            )
        )
        return 0

    if not settings.qdrant_url:
        print("QDRANT_URL is not set", file=sys.stderr)
        return 2
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    client = make_client(settings.qdrant_url, api_key, settings.qdrant_timeout_s)
    try:
        store = QdrantListingStore(client, settings.qdrant_alias)
        result = await index_listings(
            listings,
            store=store,
            embedder=embedder,
            dataset_version=meta["dataset_version"],
            pilot=bool(pilot),
            force=force,
        )
    finally:
        await client.close()
    print(json.dumps(dataclasses.asdict(result), indent=2))
    return 0


def _describe_target(url: str | None) -> str:
    """Where we would write, without printing credentials or full hostnames."""
    if not url:
        return "not set"
    if url == ":memory:" or url.startswith("path:"):
        return url
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    return f"remote ({'Qdrant Cloud' if host.endswith('cloud.qdrant.io') else host})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.ingest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build-db", help="raw files -> cleaned SQLite stats database")
    index = sub.add_parser("index", help="SQLite -> embeddings -> Qdrant (alias switch)")
    index.add_argument("--dry-run", action="store_true", help="write nothing; embed one batch")
    index.add_argument("--pilot", type=int, metavar="N", help="index N listings, alias untouched")
    index.add_argument("--force", action="store_true", help="rebuild even if up to date")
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
        cmd_index(settings, dry_run=args.dry_run, pilot=args.pilot, force=args.force)
    )


if __name__ == "__main__":
    sys.exit(main())
