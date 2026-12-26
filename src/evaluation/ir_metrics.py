"""LLM-free Information Retrieval metrics: Hit@K, Recall@K, MRR@K, and nDCG@K."""

from __future__ import annotations

import math
from collections.abc import Sequence


def deduplicate_preserve_order(doc_names: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for d in doc_names:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def hit_at_k(retrieved_docs: Sequence[str], expected_docs: Sequence[str], k: int = 5) -> float:
    if not expected_docs:
        return 0.0
    top_k = set(deduplicate_preserve_order(retrieved_docs)[:k])
    return 1.0 if top_k.intersection(expected_docs) else 0.0


def recall_at_k(retrieved_docs: Sequence[str], expected_docs: Sequence[str], k: int = 5) -> float:
    if not expected_docs:
        return 0.0
    expected = set(expected_docs)
    top_k = set(deduplicate_preserve_order(retrieved_docs)[:k])
    return len(top_k.intersection(expected)) / len(expected)


def mrr_at_k(retrieved_docs: Sequence[str], expected_docs: Sequence[str], k: int = 5) -> float:
    if not expected_docs:
        return 0.0
    expected = set(expected_docs)
    for rank, doc in enumerate(deduplicate_preserve_order(retrieved_docs)[:k], start=1):
        if doc in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_docs: Sequence[str], expected_docs: Sequence[str], k: int = 5) -> float:
    """Binary-relevance nDCG@K over deduplicated document filenames."""
    if not expected_docs:
        return 0.0
    expected = set(expected_docs)
    ranked = deduplicate_preserve_order(retrieved_docs)[:k]

    dcg = 0.0
    for rank, doc in enumerate(ranked, start=1):
        if doc in expected:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def summarize_ir_metrics(
    records: Sequence[tuple[Sequence[str], Sequence[str]]],
    k: int = 5,
) -> dict[str, float]:
    """Compute macro-averaged Hit@K, Recall@K, MRR@K, nDCG@K across answerable queries."""
    valid = [(r, e) for r, e in records if e]
    if not valid:
        return {f"hit@{k}": 0.0, f"recall@{k}": 0.0, f"mrr@{k}": 0.0, f"ndcg@{k}": 0.0, "n_queries": 0}
    n = len(valid)
    return {
        f"hit@{k}": round(sum(hit_at_k(r, e, k) for r, e in valid) / n, 4),
        f"recall@{k}": round(sum(recall_at_k(r, e, k) for r, e in valid) / n, 4),
        f"mrr@{k}": round(sum(mrr_at_k(r, e, k) for r, e in valid) / n, 4),
        f"ndcg@{k}": round(sum(ndcg_at_k(r, e, k) for r, e in valid) / n, 4),
        "n_queries": n,
    }
