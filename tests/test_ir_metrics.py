import math

from src.evaluation.ir_metrics import (
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    summarize_ir_metrics,
)


def test_ir_metrics_exact_values():
    retrieved = ["a.md", "b.md", "c.md", "d.md"]
    expected = ["b.md", "d.md"]
    assert hit_at_k(retrieved, expected, k=2) == 1.0
    assert recall_at_k(retrieved, expected, k=2) == 0.5
    assert recall_at_k(retrieved, expected, k=4) == 1.0
    assert mrr_at_k(retrieved, expected, k=4) == 0.5  # b.md at rank 2

    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert math.isclose(ndcg_at_k(retrieved, expected, k=4), dcg / idcg, rel_tol=1e-6)


def test_deduplication_prevents_chunk_inflation():
    retrieved = ["wrong.md", "wrong.md", "right.md"]
    assert mrr_at_k(retrieved, ["right.md"], k=3) == 0.5  # rank 2 after dedup


def test_summarize_ignores_unanswerable():
    summary = summarize_ir_metrics([(["a.md"], ["a.md"]), (["x.md"], [])], k=5)
    assert summary["n_queries"] == 1
    assert summary["hit@5"] == 1.0
