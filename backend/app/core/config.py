"""Application settings, read from environment variables (and backend/.env in local dev).

Every tunable value lives here, so nothing is hard-coded in the services.
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.core.ssm import load_ssm_into_environ

_REPO_ROOT = Path(__file__).resolve().parents[3]  # backend/app/core/config.py -> repo root

Environment = Literal["local", "test", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- app ---
    app_name: str = "HousingMind RAG"
    environment: Environment = "local"
    api_prefix: str = "/api/v1"
    enable_docs: bool = True

    # --- logging ---
    log_level: LogLevel = "INFO"
    log_json: bool = True

    # --- http ---
    # Comma-separated in env, e.g. CORS_ORIGINS=https://a.com,https://b.com
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    # --- data ---
    # Repo's data/ folder when run from source; the Docker image sets DATA_DIR=/app/data.
    data_dir: Path = _REPO_ROOT / "data"
    dataset: str = "metro_india"

    # --- embeddings ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    embedding_cache_dir: Path | None = None  # None = fastembed's default cache
    embedding_threads: int | None = None

    # --- vector store ---
    vector_store: Literal["qdrant", "weaviate"] = "qdrant"
    # name prefix of the versioned data in any store; also the Qdrant alias
    index_namespace: str = Field(
        default="housing_listings", validation_alias=AliasChoices("index_namespace", "qdrant_alias")
    )

    # Qdrant: http(s) URL (Cloud / docker), "path:<dir>" (embedded, local dev) or ":memory:"
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout_s: int = 30

    # Weaviate Cloud (REST endpoint; the client finds the gRPC endpoint itself)
    weaviate_url: str | None = None
    weaviate_api_key: SecretStr | None = None
    weaviate_collection: str = "HousingListing"
    weaviate_init_timeout_s: int = 30
    # hybrid search mix: 1.0 = vectors only, 0.0 = BM25 keywords only
    hybrid_alpha: float = Field(default=0.75, ge=0.0, le=1.0)

    # --- llm ---
    groq_api_key: SecretStr | None = None
    llm_parser_model: str = "openai/gpt-oss-20b"  # fast; strict JSON schema output
    llm_answer_model: str = "openai/gpt-oss-120b"
    llm_timeout_s: float = 20.0
    llm_max_answer_tokens: int = 900

    # --- query pipeline ---
    retrieval_top_k: int = 6
    answer_cache_size: int = 500  # 0 disables the cache of finished answers
    answer_cache_ttl_s: float = 6 * 3600

    # --- protection ---
    rate_limit_per_minute: int = 12  # per client IP; 0 disables rate limiting
    rate_limit_burst: int = 6  # questions allowed back to back before the limit kicks in
    # All clients together. Each fresh answer costs ~2 LLM calls / ~3.5k tokens; Groq's free
    # tier allows ~8k tokens per minute per model, so keep this low there (cached answers are free).
    global_rate_limit_per_minute: int = 30
    # Proxies in front of the app that append to X-Forwarded-For (Render, CloudFront,
    # API Gateway: 1). 0 = use the TCP peer address (direct connections, local dev).
    trusted_proxy_hops: int = 0
    # A header holding the client 'ip:port' that only a trusted proxy can set; wins over
    # X-Forwarded-For when present. AWS: CloudFront-Viewer-Address (CloudFront overwrites it,
    # and the Lambda function URL only accepts CloudFront's signed requests).
    client_ip_header: str | None = None
    max_concurrent_queries: int = 8
    queue_wait_s: float = 5.0
    max_body_bytes: int = 8_192

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / self.dataset

    @property
    def stats_db_path(self) -> Path:
        return self.data_dir / "processed" / f"{self.dataset}.sqlite"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip().rstrip("/") for item in value.split(",") if item.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard(cls, value: list[str]) -> list[str]:
        if "*" in value:
            raise ValueError("CORS_ORIGINS must list exact origins; '*' is not allowed")
        return value

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    """Settings are read once per process. Tests build their own Settings instead.

    On AWS, secrets are first copied from SSM Parameter Store into the environment
    (only when SSM_PARAMETER_PATH is set; see app.core.ssm).
    """
    load_ssm_into_environ()
    return Settings()
