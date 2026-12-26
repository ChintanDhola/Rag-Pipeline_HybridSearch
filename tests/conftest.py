"""Deterministic mock fixtures so pytest runs fast in CI without model downloads or API keys."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from src.config import Settings
from src.embeddings.base import SparseVectorData
from src.generation.generator import GroundedGenerator
from src.generation.llm_provider import MockLLMProvider
from src.retrieval.retriever import HybridRetriever
from src.schemas import DocumentChunk
from src.vectorstore.qdrant_store import QdrantHybridStore, build_qdrant_client


class FakeDenseEmbedder:
    """Bag-of-words hashed dense embedder (deterministic, fast, unit-normalized)."""

    dimension = 32

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for tok in re.findall(r"[a-z0-9_-]+", text.lower()):
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dimension
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class FakeSparseEmbedder:
    """Deterministic lexical term-frequency sparse embedder mimicking BM25 token hashing."""

    def _encode(self, text: str) -> SparseVectorData:
        counts: dict[int, float] = {}
        for tok in re.findall(r"[a-z0-9_-]+", text.lower()):
            idx = int(hashlib.sha1(tok.encode()).hexdigest()[:8], 16) % 50000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        indices = sorted(counts.keys())
        values = [counts[i] for i in indices]
        return SparseVectorData(indices=indices, values=values)

    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> SparseVectorData:
        return self._encode(query)


class FakeReranker:
    """Simple lexical overlap cross-encoder stand-in for deterministic ranking tests."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = set(re.findall(r"[a-z0-9_-]+", query.lower()))
        scores = []
        for doc in documents:
            d_tokens = set(re.findall(r"[a-z0-9_-]+", doc.lower()))
            overlap = len(q_tokens.intersection(d_tokens))
            scores.append(float(overlap) - 0.1)
        return scores


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        qdrant_mode="memory",
        qdrant_collection="test_docs",
        dense_dim=32,
        llm_provider="mock",
        min_rerank_score=-5.0,
    )


@pytest.fixture
def populated_components(test_settings: Settings):
    dense = FakeDenseEmbedder()
    sparse = FakeSparseEmbedder()
    reranker = FakeReranker()
    client = build_qdrant_client(test_settings)
    store = QdrantHybridStore(
        client=client,
        collection_name=test_settings.qdrant_collection,
        dense_dim=dense.dimension,
        fusion_method="rrf",
    )
    store.ensure_collection()

    sample_chunks = [
        DocumentChunk(
            chunk_id="00000000-0000-0000-0000-000000000001",
            content="When ERR-PG-4029 spikes on ledger-api, check PgBouncer saturation and raise pool size from 40 to 65.",
            source_file="incident_response_runbook.md",
            source_path=str(Path("data/sample_docs/incident_response_runbook.md")),
            page_number=1,
            section_title="ERR-PG-4029",
            chunk_index=0,
            element_types=["Title", "NarrativeText"],
            content_hash="aaa1",
        ),
        DocumentChunk(
            chunk_id="00000000-0000-0000-0000-000000000002",
            content="Domestic Deutsche Bahn rail uses expense code EXP-TRV-05; 1st class is allowed for trips over 4 hours.",
            source_file="hr_leave_and_expense_policy.html",
            source_path=str(Path("data/sample_docs/hr_leave_and_expense_policy.html")),
            page_number=1,
            section_title="Business Travel",
            chunk_index=0,
            element_types=["Table"],
            content_hash="bbb2",
        ),
        DocumentChunk(
            chunk_id="00000000-0000-0000-0000-000000000003",
            content="ADR-012 selects Qdrant for hybrid dense plus BM25 sparse retrieval with RRF in query_points.",
            source_file="architecture_decisions_adr.pdf",
            source_path=str(Path("data/sample_docs/architecture_decisions_adr.pdf")),
            page_number=1,
            section_title="ADR-012",
            chunk_index=0,
            element_types=["NarrativeText"],
            content_hash="ccc3",
        ),
    ]
    texts = [c.content for c in sample_chunks]
    store.upsert_chunks(sample_chunks, dense.embed_documents(texts), sparse.embed_documents(texts))

    retriever = HybridRetriever(test_settings, dense, sparse, store, reranker)
    generator = GroundedGenerator(MockLLMProvider(), min_rerank_score=test_settings.min_rerank_score)
    return test_settings, dense, sparse, reranker, store, retriever, generator
