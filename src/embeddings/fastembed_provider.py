"""ONNX-accelerated FastEmbed dense, BM25 sparse, and cross-encoder reranker providers."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from src.embeddings.base import SparseVectorData

logger = logging.getLogger(__name__)


class FastEmbedDense:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        kwargs = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextEmbedding(**kwargs)
        probe = list(self._model.embed(["dimension probe"]))[0]
        self.dimension = len(probe)
        logger.info("Loaded dense model %s (dim=%d)", model_name, self.dimension)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.passage_embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        return list(self._model.query_embed(query))[0].tolist()


class FastEmbedBM25:
    """Client-side BM25 term-frequency sparse vectors; Qdrant applies IDF server-side."""

    def __init__(self, model_name: str = "Qdrant/bm25", cache_dir: str | None = None):
        from fastembed import SparseTextEmbedding

        self.model_name = model_name
        kwargs = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = SparseTextEmbedding(**kwargs)
        logger.info("Loaded sparse BM25 model %s", model_name)

    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        if not texts:
            return []
        return [
            SparseVectorData(indices=emb.indices.tolist(), values=emb.values.tolist())
            for emb in self._model.embed(texts)
        ]

    def embed_query(self, query: str) -> SparseVectorData:
        emb = list(self._model.query_embed(query))[0]
        return SparseVectorData(indices=emb.indices.tolist(), values=emb.values.tolist())


class FastEmbedReranker:
    """Cross-encoder reranker running on ONNX Runtime via FastEmbed."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir: str | None = None,
    ):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        kwargs = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextCrossEncoder(**kwargs)
        logger.info("Loaded cross-encoder reranker %s", model_name)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        return [float(s) for s in self._model.rerank(query, list(documents))]
