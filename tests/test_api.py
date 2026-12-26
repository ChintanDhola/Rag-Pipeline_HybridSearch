from fastapi.testclient import TestClient

from src.api.main import AppContainer, create_app
from src.ingestion.pipeline import IngestionPipeline


def test_api_health_stats_and_query(populated_components):
    settings, dense, sparse, reranker, store, retriever, generator = populated_components
    container = AppContainer(
        settings=settings,
        dense_embedder=dense,
        sparse_embedder=sparse,
        reranker=reranker,
        vector_store=store,
        ingestion_pipeline=IngestionPipeline(settings, dense, sparse, store),
        retriever=retriever,
        generator=generator,
    )
    app = create_app(container=container)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert "X-Request-ID" in h.headers

        s = client.get("/stats")
        assert s.status_code == 200
        assert s.json()["points_count"] == 3

        q = client.post(
            "/query",
            json={"question": "How to fix ERR-PG-4029?", "mode": "hybrid_rerank", "top_k": 2},
        )
        assert q.status_code == 200
        body = q.json()
        assert body["abstained"] is False
        assert body["citations"][0]["source_file"] == "incident_response_runbook.md"
