"""Builds every service once at startup and closes them at shutdown.

If a dependency is missing (no stats DB, no Qdrant URL) the app still starts: /health stays
up, /ready says what is wrong, and query endpoints answer 503 instead of crashing.
"""

import asyncio
import logging
from dataclasses import dataclass

from app.core.config import Settings
from app.core.readiness import Readiness
from app.providers.embeddings import Embedder, FastEmbedEmbedder
from app.providers.llm import LLM, GroqLLM
from app.providers.vectorstore import QdrantListingStore, make_client
from app.schemas.common import CheckResult
from app.services.cache import AnswerCache
from app.services.pipeline import QueryPipeline
from app.services.query_parser import QueryParser
from app.services.retrieval import RetrievalService
from app.services.stats import Catalog, StatsService

logger = logging.getLogger(__name__)


@dataclass
class Services:
    catalog: Catalog
    stats: StatsService
    store: QdrantListingStore
    embedder: Embedder
    llm: LLM | None
    pipeline: QueryPipeline

    async def aclose(self) -> None:
        await self.store.client.close()
        if isinstance(self.llm, GroqLLM):
            await self.llm.close()


def compose(
    catalog: Catalog,
    stats: StatsService,
    store: QdrantListingStore,
    embedder: Embedder,
    llm: LLM | None,
    top_k: int,
    cache_size: int = 0,
    cache_ttl_s: float = 0,
) -> Services:
    """Wire services together (also used by tests with fakes)."""
    parser = QueryParser(catalog, llm)
    retrieval = RetrievalService(store, embedder, stats, top_k)
    cache = AnswerCache(cache_size, cache_ttl_s, catalog.meta.get("dataset_version", "?"))
    pipeline = QueryPipeline(catalog, parser, stats, retrieval, llm, cache)
    return Services(catalog, stats, store, embedder, llm, pipeline)


async def build_services(settings: Settings) -> Services:
    if not settings.qdrant_url:
        raise RuntimeError("QDRANT_URL is not set")
    stats = StatsService(settings.stats_db_path)
    catalog = await asyncio.to_thread(stats.load_catalog)

    embedder = FastEmbedEmbedder(
        settings.embedding_model,
        settings.embedding_dimension,
        cache_dir=settings.embedding_cache_dir,
        threads=settings.embedding_threads,
    )
    await asyncio.to_thread(embedder.warmup)  # load the model now, not on the first question

    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    store = QdrantListingStore(
        make_client(settings.qdrant_url, api_key, settings.qdrant_timeout_s), settings.qdrant_alias
    )

    llm: LLM | None = None
    if settings.groq_api_key:
        llm = GroqLLM(
            settings.groq_api_key.get_secret_value(),
            parser_model=settings.llm_parser_model,
            answer_model=settings.llm_answer_model,
            timeout_s=settings.llm_timeout_s,
            max_answer_tokens=settings.llm_max_answer_tokens,
        )
    else:
        logger.warning("GROQ_API_KEY not set: questions cannot be answered")
    return compose(
        catalog,
        stats,
        store,
        embedder,
        llm,
        settings.retrieval_top_k,
        settings.answer_cache_size,
        settings.answer_cache_ttl_s,
    )


def register_checks(readiness: Readiness, services: Services | None, error: str | None) -> None:
    if services is None:
        detail = error or "not started"

        async def failed() -> CheckResult:
            return CheckResult(ok=False, detail=detail)

        readiness.register("services", failed)
        return

    readiness.register("stats_db", services.stats.readiness_check)
    readiness.register("vector_store", services.store.readiness_check)

    async def same_data_version() -> CheckResult:
        version = services.catalog.meta.get("dataset_version", "?")
        target = await services.store.alias_target() or ""
        ok = f"__{version}__" in target
        return CheckResult(
            ok=ok, detail=None if ok else f"stats DB {version} does not match index '{target}'"
        )

    async def llm_configured() -> CheckResult:
        return CheckResult(ok=services.llm is not None, detail=None if services.llm else "no key")

    readiness.register("data_version", same_data_version)
    readiness.register("llm", llm_configured)
