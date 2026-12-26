"""Ragas v0.4.4+ collections API evaluation harness.

Uses `ragas.metrics.collections` (`ascore()` async interface) with `llm_factory`
and `embedding_factory`, avoiding deprecated `ragas.metrics` imports.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.config import Settings

logger = logging.getLogger(__name__)


def _build_judge(settings: Settings) -> tuple[Any, Any]:
    """Return (ragas_llm, ragas_embeddings) using modern Ragas v0.4.4+ factories."""
    from openai import AsyncOpenAI
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory

    provider = settings.eval_judge_provider
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when EVAL_JUDGE_PROVIDER=anthropic")
        import anthropic

        a_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        judge_llm = llm_factory(settings.eval_judge_model, provider="anthropic", client=a_client)
        # Anthropic does not ship native embeddings; AnswerRelevancy requires OpenAI embeddings
        if not settings.openai_api_key:
            raise ValueError(
                "AnswerRelevancy requires an embedding model; set OPENAI_API_KEY alongside Anthropic "
                "or switch EVAL_JUDGE_PROVIDER=openai."
            )
        o_client = AsyncOpenAI(api_key=settings.openai_api_key)
        judge_emb = embedding_factory("openai", model="text-embedding-3-small", client=o_client)
        return judge_llm, judge_emb

    if provider == "ollama":
        o_client = AsyncOpenAI(api_key="ollama", base_url=settings.ollama_base_url)
        judge_llm = llm_factory(settings.eval_judge_model, provider="openai", client=o_client)
        judge_emb = embedding_factory("openai", model="nomic-embed-text", client=o_client)
        return judge_llm, judge_emb

    # Default: OpenAI
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for Ragas judge evaluation.")
    o_client = AsyncOpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)
    judge_llm = llm_factory(settings.eval_judge_model, provider="openai", client=o_client)
    judge_emb = embedding_factory("openai", model="text-embedding-3-small", client=o_client)
    return judge_llm, judge_emb


def _resolve_context_precision_cls() -> Any:
    from ragas.metrics import collections as col

    for name in ("ContextPrecisionWithReference", "LLMContextPrecisionWithReference"):
        if hasattr(col, name):
            return getattr(col, name)
    raise ImportError("Could not find ContextPrecisionWithReference in ragas.metrics.collections")


async def run_ragas_suite_async(
    samples: list[dict[str, Any]],
    settings: Settings,
) -> dict[str, Any]:
    """Score answerable RAG outputs across Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall.

    Each item in `samples` requires:
      - user_input: str
      - response: str
      - retrieved_contexts: list[str]
      - reference: str
    """
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    judge_llm, judge_emb = _build_judge(settings)
    precision_cls = _resolve_context_precision_cls()

    faithfulness = Faithfulness(llm=judge_llm)
    relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_emb)
    ctx_recall = ContextRecall(llm=judge_llm)
    ctx_precision = precision_cls(llm=judge_llm)

    per_sample: list[dict[str, Any]] = []
    for item in samples:
        q = item["user_input"]
        ans = item["response"]
        ctxs = item["retrieved_contexts"]
        ref = item["reference"]

        f_res, r_res, cr_res, cp_res = await asyncio.gather(
            faithfulness.ascore(user_input=q, response=ans, retrieved_contexts=ctxs),
            relevancy.ascore(user_input=q, response=ans),
            ctx_recall.ascore(user_input=q, retrieved_contexts=ctxs, reference=ref),
            ctx_precision.ascore(user_input=q, retrieved_contexts=ctxs, reference=ref),
        )
        per_sample.append(
            {
                "id": item.get("id", ""),
                "user_input": q,
                "faithfulness": round(float(f_res.value), 4),
                "answer_relevancy": round(float(r_res.value), 4),
                "context_recall": round(float(cr_res.value), 4),
                "context_precision": round(float(cp_res.value), 4),
            }
        )

    def _mean(key: str) -> float:
        return round(sum(row[key] for row in per_sample) / len(per_sample), 4) if per_sample else 0.0

    return {
        "judge_provider": settings.eval_judge_provider,
        "judge_model": settings.eval_judge_model,
        "n_samples": len(per_sample),
        "summary": {
            "faithfulness": _mean("faithfulness"),
            "answer_relevancy": _mean("answer_relevancy"),
            "context_recall": _mean("context_recall"),
            "context_precision": _mean("context_precision"),
        },
        "samples": per_sample,
    }


def run_ragas_suite(samples: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    return asyncio.run(run_ragas_suite_async(samples, settings))
