"""Qdrant v1.21+ hybrid vector store supporting dense + BM25 sparse + RRF/DBSF fusion."""

from __future__ import annotations

import logging
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import Settings
from src.embeddings.base import SparseVectorData
from src.schemas import DocumentChunk

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"


def build_qdrant_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_mode == "memory":
        return QdrantClient(location=":memory:")
    if settings.qdrant_mode == "local":
        return QdrantClient(path=settings.qdrant_local_path)
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


class QdrantHybridStore:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        dense_dim: int,
        fusion_method: str = "rrf",
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        self.fusion_method = fusion_method

    def health_check(self) -> tuple[bool, bool]:
        try:
            exists = self.client.collection_exists(self.collection_name)
            return True, exists
        except Exception as exc:
            logger.warning("Qdrant health check failed: %s", exc)
            return False, False

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self.dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="source_file",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            # Local/in-memory mode skips dedicated payload indexes cleanly.
            pass
        logger.info("Created hybrid collection '%s' (dim=%d)", self.collection_name, self.dense_dim)

    def recreate_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self.ensure_collection()

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
        batch_size: int = 64,
    ) -> int:
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("chunks, dense_vectors, and sparse_vectors must have equal length")

        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    DENSE_VECTOR_NAME: d_vec,
                    SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=s_vec.indices,
                        values=s_vec.values,
                    ),
                },
                payload={
                    "chunk_id": chunk.chunk_id,
                    "content": chunk.content,
                    "source_file": chunk.source_file,
                    "source_path": chunk.source_path,
                    "page_number": chunk.page_number,
                    "section_title": chunk.section_title,
                    "chunk_index": chunk.chunk_index,
                    "element_types": chunk.element_types,
                    "content_hash": chunk.content_hash,
                    **chunk.metadata,
                },
            )
            for chunk, d_vec, s_vec in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )
        return len(points)

    @staticmethod
    def _build_filter(source_filter: str | None) -> models.Filter | None:
        if not source_filter:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="source_file",
                    match=models.MatchValue(value=source_filter),
                )
            ]
        )

    def search_dense(
        self,
        query_vector: list[float],
        limit: int = 20,
        source_filter: str | None = None,
    ) -> list[Any]:
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=self._build_filter(source_filter),
            limit=limit,
            with_payload=True,
        )
        return list(resp.points)

    def search_sparse(
        self,
        sparse_vector: SparseVectorData,
        limit: int = 20,
        source_filter: str | None = None,
    ) -> list[Any]:
        if not sparse_vector.indices:
            return []
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=sparse_vector.indices,
                values=sparse_vector.values,
            ),
            using=SPARSE_VECTOR_NAME,
            query_filter=self._build_filter(source_filter),
            limit=limit,
            with_payload=True,
        )
        return list(resp.points)

    def search_hybrid(
        self,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        limit: int = 20,
        prefetch_limit: int = 25,
        source_filter: str | None = None,
        fusion: str | None = None,
    ) -> list[Any]:
        q_filter = self._build_filter(source_filter)
        prefetches: list[models.Prefetch] = [
            models.Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                filter=q_filter,
                limit=prefetch_limit,
            )
        ]
        if sparse_vector.indices:
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vector.indices,
                        values=sparse_vector.values,
                    ),
                    using=SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_limit,
                )
            )

        selected_fusion = (fusion or self.fusion_method).lower()
        fusion_enum = models.Fusion.DBSF if selected_fusion == "dbsf" else models.Fusion.RRF

        resp = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=fusion_enum),
            limit=limit,
            with_payload=True,
        )
        return list(resp.points)

    def stats(self) -> tuple[int, list[str]]:
        if not self.client.collection_exists(self.collection_name):
            return 0, []
        info = self.client.get_collection(self.collection_name)
        count = int(info.points_count or 0)
        files: set[str] = set()
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["source_file"],
                with_vectors=False,
            )
            for rec in records:
                sf = (rec.payload or {}).get("source_file")
                if sf:
                    files.add(str(sf))
            if offset is None:
                break
        return count, sorted(files)
