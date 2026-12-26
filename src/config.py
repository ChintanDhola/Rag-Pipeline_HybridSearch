"""Application configuration backed by Pydantic Settings and .env files."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "rag-pipeline-hybrid-search"
    app_env: Literal["dev", "staging", "prod", "test"] = "dev"
    log_level: str = "INFO"

    # Qdrant Vector Store
    # mode="remote" connects to QDRANT_URL (Docker / Cloud)
    # mode="local" persists to QDRANT_LOCAL_PATH without Docker
    # mode="memory" runs ephemeral in-memory Qdrant (great for tests/CI)
    qdrant_mode: Literal["remote", "local", "memory"] = "remote"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_local_path: str = "./.qdrant_local"
    qdrant_collection: str = "internal_docs"

    # Embeddings & Reranker (FastEmbed ONNX — no PyTorch GPU required)
    dense_model: str = "BAAI/bge-small-en-v1.5"
    dense_dim: int = 384
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    fastembed_cache_dir: str | None = None

    # Chunking
    chunk_max_chars: int = Field(default=1000, ge=200, le=8000)
    chunk_new_after_chars: int = Field(default=800, ge=100, le=7000)
    chunk_combine_under_chars: int = Field(default=200, ge=0, le=2000)
    chunk_overlap_chars: int = Field(default=100, ge=0, le=500)
    pdf_strategy: Literal["fast", "hi_res", "auto"] = "fast"

    # Retrieval defaults
    prefetch_limit: int = Field(default=25, ge=5, le=200)
    fusion_method: Literal["rrf", "dbsf"] = "rrf"
    rrf_k: int = Field(default=60, ge=1, le=200)
    default_top_k: int = Field(default=5, ge=1, le=20)
    min_rerank_score: float = -8.0

    # LLM Provider
    # Note: Anthropic SDK v2.x (API 2026-10-21) removed temperature/top_p/top_k.
    # OpenAI deprecated gpt-4o / gpt-4o-mini (Oct 2026 notice; mini removal Jan 14, 2027).
    llm_provider: Literal["anthropic", "openai", "ollama", "mock"] = "anthropic"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-6"
    openai_api_key: str | None = None
    openai_model: str = "gpt-6-luna"
    openai_base_url: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1:8b"
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: float = Field(default=45.0, ge=5.0, le=180.0)

    # Evaluation Judge (defaults follow llm_provider unless overridden)
    eval_judge_provider: Literal["openai", "anthropic", "ollama"] = "openai"
    eval_judge_model: str = "gpt-6-luna"


@lru_cache
def get_settings() -> Settings:
    return Settings()
