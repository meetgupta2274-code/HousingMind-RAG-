"""Pick and connect the vector store named by the VECTOR_STORE setting."""

from app.core.config import Settings
from app.providers.vectorstore import ListingVectorStore, QdrantListingStore, make_client


async def make_vector_store(settings: Settings) -> ListingVectorStore:
    if settings.vector_store == "weaviate":
        if not settings.weaviate_url or not settings.weaviate_api_key:
            raise RuntimeError("VECTOR_STORE=weaviate needs WEAVIATE_URL and WEAVIATE_API_KEY")
        from app.providers.weaviate_store import WeaviateListingStore  # only load when used

        return await WeaviateListingStore.connect(
            settings.weaviate_url,
            settings.weaviate_api_key.get_secret_value(),
            collection=settings.weaviate_collection,
            namespace=settings.index_namespace,
            alpha=settings.hybrid_alpha,
            init_timeout_s=settings.weaviate_init_timeout_s,
        )
    if not settings.qdrant_url:
        raise RuntimeError("VECTOR_STORE=qdrant needs QDRANT_URL")
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantListingStore(
        make_client(settings.qdrant_url, api_key, settings.qdrant_timeout_s),
        settings.index_namespace,
    )
