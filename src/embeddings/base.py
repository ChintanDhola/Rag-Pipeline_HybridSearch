"""Provider protocols for dense embeddings, sparse BM25 vectors, and reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SparseVectorData:
    indices: list[int]
    values: list[float]


class DenseEmbedder(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]: ...

    def embed_query(self, query: str) -> SparseVectorData: ...


class Reranker(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...
