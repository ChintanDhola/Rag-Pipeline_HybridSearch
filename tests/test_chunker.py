from src.ingestion.chunker import compute_content_hash, make_chunk_id


def test_make_chunk_id_is_deterministic_uuid():
    h = compute_content_hash("Hello world")
    id1 = make_chunk_id("policy.md", 0, h)
    id2 = make_chunk_id("policy.md", 0, h)
    id3 = make_chunk_id("policy.md", 1, h)
    assert id1 == id2
    assert id1 != id3
    assert len(id1) == 36
