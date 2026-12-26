"""Explicit Reciprocal Rank Fusion (RRF) utilities for custom weighting & unit tests."""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Combine multiple ranked document ID lists via weighted RRF.

    Formula:
        score(d) = sum_{r in rankings} w_r / (k + rank_r(d) + 1)

    RRF ignores raw score magnitudes so cosine similarity (0..1) and BM25 scores (0..inf)
    never dominate each other unfairly.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    scores: dict[str, float] = {}
    for ranking, weight in zip(ranked_lists, weights, strict=True):
        seen: set[str] = set()
        for rank, item_id in enumerate(ranking):
            if item_id in seen:
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank + 1)

    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
