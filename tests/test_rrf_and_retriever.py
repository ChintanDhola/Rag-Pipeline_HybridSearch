from src.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_promotes_document_ranked_in_both_lists():
    dense = ["docA", "docB", "docC"]
    bm25 = ["docD", "docB", "docA"]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    top_ids = [doc_id for doc_id, _ in fused]
    # docA (rank 0 + rank 2) and docB (rank 1 + rank 1) beat docD (only bm25)
    assert set(top_ids[:2]) == {"docA", "docB"}


def test_hybrid_retriever_all_modes(populated_components):
    _, _, _, _, _, retriever, _ = populated_components
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        chunks, ret_ms, rerank_ms = retriever.retrieve("ERR-PG-4029 PgBouncer", mode=mode, top_k=2)
        assert len(chunks) >= 1
        assert ret_ms >= 0.0
        assert chunks[0].source_file == "incident_response_runbook.md"
        if mode == "hybrid_rerank":
            assert chunks[0].rerank_score is not None
            assert rerank_ms >= 0.0


def test_source_filter(populated_components):
    _, _, _, _, _, retriever, _ = populated_components
    chunks, _, _ = retriever.retrieve(
        "Qdrant", mode="hybrid", top_k=5, source_filter="architecture_decisions_adr.pdf"
    )
    assert chunks
    assert all(c.source_file == "architecture_decisions_adr.pdf" for c in chunks)
