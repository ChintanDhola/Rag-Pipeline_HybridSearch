"""Grounded answer generation with strict citation validation and abstention handling."""

from __future__ import annotations

import re
import time

from src.generation.llm_provider import LLMClient
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.schemas import Citation, LatencyBreakdown, QueryResponse, RetrievalMode, RetrievedChunk

ABSTENTION_MARKER = "INSUFFICIENT_CONTEXT"
_CITATION_TAG_RE = re.compile(r"\[(S\d+)\]")


def format_context_blocks(chunks: list[RetrievedChunk]) -> tuple[str, dict[str, RetrievedChunk]]:
    """Build numbered [S1], [S2]... context blocks and lookup map."""
    blocks: list[str] = []
    source_map: dict[str, RetrievedChunk] = {}

    for idx, chunk in enumerate(chunks, start=1):
        tag = f"S{idx}"
        source_map[tag] = chunk
        page_str = f" | Page {chunk.page_number}" if chunk.page_number is not None else ""
        sec_str = f" | Section: {chunk.section_title}" if chunk.section_title else ""
        blocks.append(f"[{tag}] Source: {chunk.source_file}{page_str}{sec_str}\n{chunk.content}")

    return "\n\n".join(blocks), source_map


def validate_and_build_citations(
    answer: str,
    source_map: dict[str, RetrievedChunk],
) -> tuple[list[Citation], list[str]]:
    """Extract cited tags, map them to real chunks, and warn on any phantom/hallucinated tags."""
    cited_tags = list(dict.fromkeys(_CITATION_TAG_RE.findall(answer)))
    citations: list[Citation] = []
    warnings: list[str] = []

    for tag in cited_tags:
        chunk = source_map.get(tag)
        if chunk is None:
            warnings.append(f"Removed phantom citation [{tag}] not present in retrieved context.")
            continue
        excerpt = " ".join(chunk.content.split())
        if len(excerpt) > 220:
            excerpt = excerpt[:217] + "..."
        citations.append(
            Citation(
                citation_id=f"[{tag}]",
                chunk_id=chunk.chunk_id,
                source_file=chunk.source_file,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                score=round(chunk.score, 4),
                excerpt=excerpt,
            )
        )
    return citations, warnings


class GroundedGenerator:
    def __init__(self, llm_client: LLMClient, min_rerank_score: float = -8.0) -> None:
        self.llm = llm_client
        self.min_rerank_score = min_rerank_score

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        *,
        mode: RetrievalMode,
        retrieval_ms: float,
        rerank_ms: float,
        include_debug_chunks: bool = True,
    ) -> QueryResponse:
        warnings: list[str] = []

        # Early abstention if nothing retrieved or top rerank score is far below floor
        if not chunks:
            return QueryResponse(
                question=question,
                answer="INSUFFICIENT_CONTEXT: No relevant documents were retrieved from the index.",
                abstained=True,
                citations=[],
                retrieval_mode=mode,
                llm_provider=self.llm.provider_name,
                llm_model=self.llm.model_name,
                latency=LatencyBreakdown(
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=0.0,
                    total_ms=round(retrieval_ms + rerank_ms, 2),
                ),
                retrieved_chunks=[],
                warnings=["Zero documents retrieved."],
            )

        if (
            mode == "hybrid_rerank"
            and chunks[0].rerank_score is not None
            and chunks[0].rerank_score < self.min_rerank_score
        ):
            warnings.append(
                f"Top rerank score ({chunks[0].rerank_score:.2f}) fell below threshold "
                f"({self.min_rerank_score:.2f}); triggered safe abstention."
            )
            return QueryResponse(
                question=question,
                answer="INSUFFICIENT_CONTEXT: The retrieved documents did not match this question with sufficient confidence.",
                abstained=True,
                citations=[],
                retrieval_mode=mode,
                llm_provider=self.llm.provider_name,
                llm_model=self.llm.model_name,
                latency=LatencyBreakdown(
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=0.0,
                    total_ms=round(retrieval_ms + rerank_ms, 2),
                ),
                retrieved_chunks=chunks if include_debug_chunks else [],
                warnings=warnings,
            )

        context_str, source_map = format_context_blocks(chunks)
        user_prompt = build_user_prompt(question, context_str)

        t_gen = time.perf_counter()
        raw_answer = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        abstained = ABSTENTION_MARKER in raw_answer.upper()
        citations: list[Citation] = []
        if not abstained:
            citations, cite_warnings = validate_and_build_citations(raw_answer, source_map)
            warnings.extend(cite_warnings)
            if not citations:
                warnings.append("Answer contained no inline [S#] citation tags; review grounding.")

        return QueryResponse(
            question=question,
            answer=raw_answer,
            abstained=abstained,
            citations=citations,
            retrieval_mode=mode,
            llm_provider=self.llm.provider_name,
            llm_model=self.llm.model_name,
            latency=LatencyBreakdown(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=gen_ms,
                total_ms=round(retrieval_ms + rerank_ms + gen_ms, 2),
            ),
            retrieved_chunks=chunks if include_debug_chunks else [],
            warnings=warnings,
        )
