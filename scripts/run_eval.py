"""Run retrieval ablation (Dense vs BM25 vs Hybrid RRF vs Hybrid+Rerank) and optional Ragas evals.

Examples:
    # Fast, zero-API-key retrieval benchmark across all 4 modes:
    python scripts/run_eval.py --k 5

    # Full end-to-end benchmark including Ragas v0.4.4+ LLM judge metrics:
    python scripts/run_eval.py --k 5 --with-ragas --ragas-mode hybrid_rerank
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.embeddings.fastembed_provider import FastEmbedBM25, FastEmbedDense, FastEmbedReranker
from src.evaluation.ir_metrics import summarize_ir_metrics
from src.evaluation.ragas_eval import run_ragas_suite
from src.generation.generator import GroundedGenerator
from src.generation.llm_provider import build_llm_provider
from src.logging_config import configure_logging
from src.retrieval.retriever import HybridRetriever
from src.schemas import RetrievalMode
from src.vectorstore.qdrant_store import QdrantHybridStore, build_qdrant_client

MODES: list[RetrievalMode] = ["dense", "bm25", "hybrid", "hybrid_rerank"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hybrid RAG retrieval & generation quality.")
    parser.add_argument("--dataset", default="evals/golden_dataset.json")
    parser.add_argument("--output", default="evals/results/latest_eval.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--with-ragas", action="store_true", help="Also score generation via Ragas v0.4.4+")
    parser.add_argument("--ragas-mode", default="hybrid_rerank", choices=MODES)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    dense = FastEmbedDense(settings.dense_model, cache_dir=settings.fastembed_cache_dir)
    sparse = FastEmbedBM25(settings.sparse_model, cache_dir=settings.fastembed_cache_dir)
    reranker = FastEmbedReranker(settings.reranker_model, cache_dir=settings.fastembed_cache_dir)
    store = QdrantHybridStore(
        client=build_qdrant_client(settings),
        collection_name=settings.qdrant_collection,
        dense_dim=dense.dimension,
        fusion_method=settings.fusion_method,
    )
    count, _ = store.stats()
    if count == 0:
        raise RuntimeError(
            f"Qdrant collection '{settings.qdrant_collection}' is empty. "
            "Run `python scripts/ingest.py --input data/sample_docs` first."
        )

    retriever = HybridRetriever(settings, dense, sparse, store, reranker)

    retrieval_ablation: dict[str, dict[str, Any]] = {}
    category_breakdown: dict[str, dict[str, dict[str, float]]] = {}

    for mode in MODES:
        records: list[tuple[list[str], list[str]]] = []
        by_cat: dict[str, list[tuple[list[str], list[str]]]] = {}
        latencies: list[float] = []

        for item in dataset:
            if item.get("unanswerable"):
                continue
            chunks, ret_ms, rerank_ms = retriever.retrieve(item["question"], mode=mode, top_k=args.k)
            retrieved_docs = [c.source_file for c in chunks]
            expected_docs = item["expected_docs"]
            records.append((retrieved_docs, expected_docs))
            by_cat.setdefault(item.get("category", "general"), []).append((retrieved_docs, expected_docs))
            latencies.append(ret_ms + rerank_ms)

        summary = summarize_ir_metrics(records, k=args.k)
        summary["avg_latency_ms"] = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        retrieval_ablation[mode] = summary

        category_breakdown[mode] = {
            cat: summarize_ir_metrics(pairs, k=args.k) for cat, pairs in sorted(by_cat.items())
        }

    # Check abstention accuracy on unanswerable items for hybrid_rerank
    llm = build_llm_provider(settings)
    generator = GroundedGenerator(llm, min_rerank_score=settings.min_rerank_score)
    unanswerable = [item for item in dataset if item.get("unanswerable")]
    abstention_hits = 0
    for item in unanswerable:
        chunks, ret_ms, rerank_ms = retriever.retrieve(item["question"], mode="hybrid_rerank", top_k=args.k)
        resp = generator.generate(
            item["question"], chunks, mode="hybrid_rerank", retrieval_ms=ret_ms, rerank_ms=rerank_ms
        )
        if resp.abstained:
            abstention_hits += 1

    output: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": args.dataset,
        "k": args.k,
        "config": {
            "dense_model": settings.dense_model,
            "sparse_model": settings.sparse_model,
            "reranker_model": settings.reranker_model,
            "fusion_method": settings.fusion_method,
            "llm_provider": llm.provider_name,
            "llm_model": llm.model_name,
        },
        "retrieval_ablation": retrieval_ablation,
        "category_breakdown": category_breakdown,
        "abstention": {
            "unanswerable_total": len(unanswerable),
            "correctly_abstained": abstention_hits,
            "rate": round(abstention_hits / len(unanswerable), 4) if unanswerable else None,
        },
        "ragas": None,
    }

    if args.with_ragas:
        ragas_samples: list[dict[str, Any]] = []
        for item in dataset:
            if item.get("unanswerable"):
                continue
            chunks, ret_ms, rerank_ms = retriever.retrieve(
                item["question"], mode=args.ragas_mode, top_k=args.k
            )
            resp = generator.generate(
                item["question"], chunks, mode=args.ragas_mode, retrieval_ms=ret_ms, rerank_ms=rerank_ms
            )
            ragas_samples.append(
                {
                    "id": item["id"],
                    "user_input": item["question"],
                    "response": resp.answer,
                    "retrieved_contexts": [c.content for c in chunks],
                    "reference": item["ground_truth"],
                }
            )
        output["ragas"] = run_ragas_suite(ragas_samples, settings)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {out_path}")
    print("\n=== Retrieval Ablation Summary ===")
    header = f"{'Mode':<16} {'Hit@K':>8} {'Recall@K':>10} {'MRR@K':>8} {'nDCG@K':>8} {'Avg ms':>9}"
    print(header)
    print("-" * len(header))
    for mode in MODES:
        m = retrieval_ablation[mode]
        print(
            f"{mode:<16} {m[f'hit@{args.k}']:>8.3f} {m[f'recall@{args.k}']:>10.3f} "
            f"{m[f'mrr@{args.k}']:>8.3f} {m[f'ndcg@{args.k}']:>8.3f} {m['avg_latency_ms']:>9.1f}"
        )


if __name__ == "__main__":
    main()
