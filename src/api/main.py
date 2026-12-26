"""FastAPI service exposing ingestion, hybrid RAG query, health, and collection telemetry."""

from __future__ import annotations

import logging
import tempfile
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src import __version__
from src.config import Settings, get_settings
from src.embeddings.base import DenseEmbedder, Reranker, SparseEmbedder
from src.embeddings.fastembed_provider import FastEmbedBM25, FastEmbedDense, FastEmbedReranker
from src.generation.generator import GroundedGenerator
from src.generation.llm_provider import build_llm_provider
from src.ingestion.loader import SUPPORTED_EXTENSIONS
from src.ingestion.pipeline import IngestionPipeline
from src.logging_config import configure_logging, request_id_ctx
from src.retrieval.retriever import HybridRetriever
from src.schemas import (
    CollectionStatsResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from src.vectorstore.qdrant_store import QdrantHybridStore, build_qdrant_client

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB per file


@dataclass
class AppContainer:
    settings: Settings
    dense_embedder: DenseEmbedder
    sparse_embedder: SparseEmbedder
    reranker: Reranker | None
    vector_store: QdrantHybridStore
    ingestion_pipeline: IngestionPipeline
    retriever: HybridRetriever
    generator: GroundedGenerator


def _sanitize_filename(raw_name: str | None) -> str:
    """Strip any directory components across Windows/POSIX paths."""
    name = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    if not name or name in {".", ".."}:
        return ""
    return name


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


ContainerDep = Annotated[AppContainer, Depends(get_container)]


def build_default_container(settings: Settings) -> AppContainer:
    dense = FastEmbedDense(settings.dense_model, cache_dir=settings.fastembed_cache_dir)
    sparse = FastEmbedBM25(settings.sparse_model, cache_dir=settings.fastembed_cache_dir)
    reranker = FastEmbedReranker(settings.reranker_model, cache_dir=settings.fastembed_cache_dir)
    client = build_qdrant_client(settings)
    store = QdrantHybridStore(
        client=client,
        collection_name=settings.qdrant_collection,
        dense_dim=dense.dimension,
        fusion_method=settings.fusion_method,
    )
    store.ensure_collection()
    llm = build_llm_provider(settings)
    return AppContainer(
        settings=settings,
        dense_embedder=dense,
        sparse_embedder=sparse,
        reranker=reranker,
        vector_store=store,
        ingestion_pipeline=IngestionPipeline(settings, dense, sparse, store),
        retriever=HybridRetriever(settings, dense, sparse, store, reranker),
        generator=GroundedGenerator(llm, min_rerank_score=settings.min_rerank_score),
    )


def create_app(container: AppContainer | None = None) -> FastAPI:
    settings = container.settings if container else get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container is not None:
            app.state.container = container
        else:
            app.state.container = build_default_container(settings)
        logger.info("Service ready (env=%s, collection=%s)", settings.app_env, settings.qdrant_collection)
        yield

    app = FastAPI(
        title="RAG Pipeline with Hybrid Search",
        description="Grounded enterprise Q&A powered by Unstructured, Qdrant (Dense + BM25 RRF), Cross-Encoder Reranking, and Ragas.",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:12])
        token = request_id_ctx.set(req_id)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
            return response
        finally:
            request_id_ctx.reset(token)

    @app.get("/health", response_model=HealthResponse, tags=["Ops"])
    def health(c: ContainerDep) -> HealthResponse:
        connected, exists = c.vector_store.health_check()
        return HealthResponse(
            status="ok" if connected else "degraded",
            qdrant_connected=connected,
            collection_exists=exists,
            llm_provider=c.generator.llm.provider_name,
            version=__version__,
        )

    @app.get("/stats", response_model=CollectionStatsResponse, tags=["Ops"])
    def stats(c: ContainerDep) -> CollectionStatsResponse:
        count, files = c.vector_store.stats()
        return CollectionStatsResponse(
            collection=c.settings.qdrant_collection,
            qdrant_mode=c.settings.qdrant_mode,
            points_count=count,
            dense_model=c.settings.dense_model,
            sparse_model=c.settings.sparse_model,
            reranker_model=c.settings.reranker_model,
            indexed_files=files,
        )

    @app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
    def ingest(req: IngestRequest, c: ContainerDep) -> IngestResponse:
        try:
            return c.ingestion_pipeline.run(req.input_path, reset_collection=req.reset_collection)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Ingestion failed")
            raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}") from exc

    @app.post("/ingest/upload", response_model=IngestResponse, tags=["Ingestion"])
    def ingest_upload(
        files: Annotated[list[UploadFile], File(description="One or more documents to index")],
        c: ContainerDep,
        reset_collection: Annotated[bool, Form()] = False,
    ) -> IngestResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            seen_names: set[str] = set()

            for upload in files:
                safe_name = _sanitize_filename(upload.filename)
                if not safe_name:
                    raise HTTPException(status_code=400, detail="Uploaded file has an invalid filename.")
                ext = Path(safe_name).suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported file type '{ext}' for '{safe_name}'. Allowed: {allowed}",
                    )
                if safe_name in seen_names:
                    raise HTTPException(status_code=400, detail=f"Duplicate filename in upload: {safe_name}")
                seen_names.add(safe_name)

                dest = tmp_path / safe_name
                size = 0
                with dest.open("wb") as out:
                    while chunk := upload.file.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail=f"'{safe_name}' exceeds the 50 MB upload limit.",
                            )
                        out.write(chunk)
                if size == 0:
                    raise HTTPException(status_code=400, detail=f"'{safe_name}' is empty.")

            try:
                return c.ingestion_pipeline.run(tmp_path, reset_collection=reset_collection)
            except Exception as exc:
                logger.exception("Upload ingestion failed")
                raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}") from exc

    @app.post("/query", response_model=QueryResponse, tags=["RAG"])
    def query(req: QueryRequest, c: ContainerDep) -> QueryResponse:
        try:
            chunks, ret_ms, rerank_ms = c.retriever.retrieve(
                req.question,
                mode=req.mode,
                top_k=req.top_k,
                source_filter=req.source_filter,
            )
            return c.generator.generate(
                req.question,
                chunks,
                mode=req.mode,
                retrieval_ms=ret_ms,
                rerank_ms=rerank_ms,
                include_debug_chunks=req.include_debug_chunks,
            )
        except Exception as exc:
            logger.exception("Query pipeline failed")
            raise HTTPException(status_code=500, detail=f"Query error: {exc}") from exc

    return app


app = create_app() if __name__ == "__main__" else None