from src.generation.generator import GroundedGenerator, validate_and_build_citations
from src.generation.llm_provider import MockLLMProvider
from src.schemas import RetrievedChunk


def _chunk(tag_num: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"cid-{tag_num}",
        content=f"Policy fact {tag_num}.",
        source_file=f"doc_{tag_num}.md",
        score=0.9,
        rerank_score=2.5,
        retrieval_mode="hybrid_rerank",
    )


def test_validate_citations_drops_phantom_tags():
    source_map = {"S1": _chunk(1)}
    citations, warnings = validate_and_build_citations("Fact [S1] and hallucinated [S9].", source_map)
    assert [c.citation_id for c in citations] == ["[S1]"]
    assert any("[S9]" in w for w in warnings)


def test_generator_abstains_on_empty_retrieval():
    gen = GroundedGenerator(MockLLMProvider())
    resp = gen.generate("Bonus?", [], mode="hybrid_rerank", retrieval_ms=1.0, rerank_ms=0.0)
    assert resp.abstained is True
    assert resp.citations == []
