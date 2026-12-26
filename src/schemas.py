"""Shared Pydantic v2 schemas for ingestion, retrieval, generation, and API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class DocumentChunk(BaseModel):
    chunk_id: str = Field(..., description="Deterministic UUIDv5 derived from source & content")
    content: str = Field(..., min_length=1)
    source_file: str
    source_path: str
    page_number: int | None = None
    section_title: str | None = None
    chunk_index: int = 0
    element_types: list[str] = Field(default_factory=list)
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    content: str
    source_file: str
    page_number: int | None = None
    section_title: str | None = None
    chunk_index: int = 0
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None
    retrieval_mode: RetrievalMode


class Citation(BaseModel):
    citation_id: str = Field(..., description="Short citation key e.g. [S1]")
    chunk_id: str
    source_file: str
    page_number: int | None = None
    section_title: str | None = None
    score: float
    excerpt: str


class LatencyBreakdown(BaseModel):
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class IngestRequest(BaseModel):
    input_path: str = Field(default="data/sample_docs")
    reset_collection: bool = False


class IngestResponse(BaseModel):
    documents_processed: int
    chunks_indexed: int
    collection: str
    duration_ms: float
    skipped_files: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    source_filter: str | None = Field(
        default=None,
        description="Optional exact filename filter, e.g. incident_response_runbook.md",
    )
    include_debug_chunks: bool = True


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[Citation]
    retrieval_mode: RetrievalMode
    llm_provider: str
    llm_model: str
    latency: LatencyBreakdown
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CollectionStatsResponse(BaseModel):
    collection: str
    qdrant_mode: str
    points_count: int
    dense_model: str
    sparse_model: str
    reranker_model: str
    indexed_files: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant_connected: bool
    collection_exists: bool
    llm_provider: str
    version: str
