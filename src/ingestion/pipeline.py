"""End-to-end ingestion orchestration: discover -> partition -> chunk -> embed -> upsert."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from src.config import Settings
from src.embeddings.base import DenseEmbedder, SparseEmbedder
from src.ingestion.chunker import chunk_elements
from src.ingestion.loader import discover_documents, load_elements
from src.schemas import DocumentChunk, IngestResponse
from src.vectorstore.qdrant_store import QdrantHybridStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        vector_store: QdrantHybridStore,
    ) -> None:
        self.settings = settings
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.vector_store = vector_store

    def run(self, input_path: str | Path, reset_collection: bool = False) -> IngestResponse:
        t0 = time.perf_counter()
        if reset_collection:
            self.vector_store.recreate_collection()
        else:
            self.vector_store.ensure_collection()

        files = discover_documents(input_path)
        all_chunks: list[DocumentChunk] = []
        skipped: list[str] = []
        docs_processed = 0

        for file_path in files:
            try:
                elements = load_elements(file_path, pdf_strategy=self.settings.pdf_strategy)
                chunks = chunk_elements(
                    elements,
                    file_path,
                    max_characters=self.settings.chunk_max_chars,
                    new_after_n_chars=self.settings.chunk_new_after_chars,
                    combine_text_under_n_chars=self.settings.chunk_combine_under_chars,
                    overlap=self.settings.chunk_overlap_chars,
                )
                if not chunks:
                    skipped.append(file_path.name)
                    continue
                all_chunks.extend(chunks)
                docs_processed += 1
            except Exception as exc:
                logger.exception("Failed ingesting %s: %s", file_path.name, exc)
                skipped.append(f"{file_path.name} ({type(exc).__name__})")

        if all_chunks:
            texts = [c.content for c in all_chunks]
            dense_vecs = self.dense_embedder.embed_documents(texts)
            sparse_vecs = self.sparse_embedder.embed_documents(texts)
            self.vector_store.upsert_chunks(all_chunks, dense_vecs, sparse_vecs)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Ingestion complete: %d docs, %d chunks indexed in %.1f ms",
            docs_processed,
            len(all_chunks),
            elapsed_ms,
        )
        return IngestResponse(
            documents_processed=docs_processed,
            chunks_indexed=len(all_chunks),
            collection=self.settings.qdrant_collection,
            duration_ms=round(elapsed_ms, 2),
            skipped_files=skipped,
        )
