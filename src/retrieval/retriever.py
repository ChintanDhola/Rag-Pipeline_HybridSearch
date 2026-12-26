"""Multi-mode retriever: dense | bm25 | hybrid (Qdrant RRF/DBSF) | hybrid_rerank."""

from __future__ import annotations

import logging
import time
from typing import Any

from src.config import Settings
from src.embeddings.base import DenseEmbedder, Reranker, SparseEmbedder
from src.schemas import RetrievalMode, RetrievedChunk
from src.vectorstore.qdrant_store import QdrantHybridStore

logger = logging.getLogger(__name__)


def _point_to_chunk(
    point: Any,
    mode: RetrievalMode,
    *,
    score: float | None = None,
    dense_rank: int | None = None,
    sparse_rank: int | None = None,
    rerank_score: float | None = None,
) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=str(payload.get("chunk_id", point.id)),
        content=str(payload.get("content", "")),
        source_file=str(payload.get("source_file", "unknown")),
        page_number=payload.get("page_number"),
        section_title=payload.get("section_title"),
        chunk_index=int(payload.get("chunk_index", 0)),
        score=float(point.score if score is None else score),
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
        rerank_score=rerank_score,
        retrieval_mode=mode,
    )


class HybridRetriever:
    """Executes first-stage retrieval in Qdrant plus optional cross-encoder reranking."""

    def __init__(
        self,
        settings: Settings,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        vector_store: QdrantHybridStore,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.vector_store = vector_store
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> tuple[list[RetrievedChunk], float, float]:
        """Return (chunks, retrieval_ms, rerank_ms)."""
        t0 = time.perf_counter()
        prefetch_k = max(self.settings.prefetch_limit, top_k * 4)

        if mode == "dense":
            d_vec = self.dense_embedder.embed_query(query)
            points = self.vector_store.search_dense(d_vec, limit=top_k, source_filter=source_filter)
            chunks = [
                _point_to_chunk(p, "dense", dense_rank=i + 1)
                for i, p in enumerate(points)
            ]
            return chunks, round((time.perf_counter() - t0) * 1000.0, 2), 0.0

        if mode == "bm25":
            s_vec = self.sparse_embedder.embed_query(query)
            points = self.vector_store.search_sparse(s_vec, limit=top_k, source_filter=source_filter)
            chunks = [
                _point_to_chunk(p, "bm25", sparse_rank=i + 1)
                for i, p in enumerate(points)
            ]
            return chunks, round((time.perf_counter() - t0) * 1000.0, 2), 0.0

        # Hybrid / Hybrid + Rerank: fetch rank diagnostics + Qdrant server-side fusion
        d_vec = self.dense_embedder.embed_query(query)
        s_vec = self.sparse_embedder.embed_query(query)

        # Capture individual branch ranks for observability/debugging traces
        dense_branch = self.vector_store.search_dense(
            d_vec, limit=prefetch_k, source_filter=source_filter
        )
        sparse_branch = self.vector_store.search_sparse(
            s_vec, limit=prefetch_k, source_filter=source_filter
        )
        dense_ranks = {str((p.payload or {}).get("chunk_id", p.id)): i + 1 for i, p in enumerate(dense_branch)}
        sparse_ranks = {str((p.payload or {}).get("chunk_id", p.id)): i + 1 for i, p in enumerate(sparse_branch)}

        candidate_limit = top_k if mode == "hybrid" else prefetch_k
        fused_points = self.vector_store.search_hybrid(
            d_vec,
            s_vec,
            limit=candidate_limit,
            prefetch_limit=prefetch_k,
            source_filter=source_filter,
            fusion=self.settings.fusion_method,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if mode == "hybrid":
            chunks = [
                _point_to_chunk(
                    p,
                    "hybrid",
                    dense_rank=dense_ranks.get(str((p.payload or {}).get("chunk_id", p.id))),
                    sparse_rank=sparse_ranks.get(str((p.payload or {}).get("chunk_id", p.id))),
                )
                for p in fused_points[:top_k]
            ]
            return chunks, retrieval_ms, 0.0

        # Cross-encoder rerank stage
        if not fused_points:
            return [], retrieval_ms, 0.0

        if self.reranker is None:
            logger.warning("Reranker not configured; falling back to hybrid RRF order.")
            chunks = [
                _point_to_chunk(
                    p,
                    "hybrid",
                    dense_rank=dense_ranks.get(str((p.payload or {}).get("chunk_id", p.id))),
                    sparse_rank=sparse_ranks.get(str((p.payload or {}).get("chunk_id", p.id))),
                )
                for p in fused_points[:top_k]
            ]
            return chunks, retrieval_ms, 0.0

        t_rerank = time.perf_counter()
        docs_text = [str((p.payload or {}).get("content", "")) for p in fused_points]
        rerank_scores = self.reranker.score(query, docs_text)
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 2)

        paired = sorted(
            zip(fused_points, rerank_scores, strict=True),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        chunks = [
            _point_to_chunk(
                p,
                "hybrid_rerank",
                score=r_score,
                dense_rank=dense_ranks.get(str((p.payload or {}).get("chunk_id", p.id))),
                sparse_rank=sparse_ranks.get(str((p.payload or {}).get("chunk_id", p.id))),
                rerank_score=round(r_score, 4),
            )
            for p, r_score in paired
        ]
        return chunks, retrieval_ms, rerank_ms
