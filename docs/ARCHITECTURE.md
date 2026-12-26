# Architecture Deep Dive

This document explains the engineering decisions behind `rag-pipeline-hybrid-search`, including data flow, Qdrant vector schema, retrieval math, failure modes, security hygiene, and how to scale the system for production traffic.

## 1. End-to-End Data Flow

### Offline Ingestion (`src/ingestion/`)
1. **Discovery (`loader.py`):** Walks a file or directory for supported internal doc types (`.md`, `.txt`, `.html`, `.htm`, `.pdf`, `.docx`, `.pptx`, `.csv`, `.rst`).
2. **Typed Partitioning (`unstructured`):** Extracts semantic element types (`Title`, `NarrativeText`, `Table`, `ListItem`) and drops boilerplate (`Header`, `Footer`, `PageNumber`) before chunking so repeated page chrome never pollutes embeddings or BM25 term frequencies.
3. **Title-Aware Chunking (`chunker.py`):** Groups elements via `chunk_by_title()` (`max_characters=1000`, `new_after_n_chars=800`, `combine_text_under_n_chars=200`, `overlap=100`) to preserve heading-to-body boundaries and page numbers.
4. **Deterministic IDs:** Each chunk gets a UUIDv5 generated from `(source_file, chunk_index, sha256(content)[:16])`. Re-running ingestion updates points idempotently in place instead of appending duplicates.
5. **Dual Representation (`fastembed_provider.py`):**
   - **Dense vector:** `BAAI/bge-small-en-v1.5` (384-d cosine-normalized ONNX embeddings).
   - **Sparse vector:** `Qdrant/bm25` term-frequency sparse vectors; Qdrant applies `Modifier.IDF` server-side across the live corpus.

### Online Query (`src/retrieval/` + `src/generation/`)
1. **Dual Query Encoding:** Encodes the question into both a 384-d dense vector and a BM25 sparse vector.
2. **First-Stage Hybrid Prefetch (`qdrant_store.py`):** Sends two `Prefetch` queries (`limit=25` by default) to Qdrant inside one `query_points()` call, applying optional `source_file` payload filters *before* scoring.
3. **Rank Fusion:** Merges both candidate sets server-side using `Fusion.RRF` (default) or `Fusion.DBSF` (configurable via `FUSION_METHOD`). Individual branch ranks (`dense_rank`, `sparse_rank`) are captured for UI debug traces.
4. **Cross-Encoder Reranking (`retriever.py`):** Scores `(query, chunk_text)` pairs jointly using `Xenova/ms-marco-MiniLM-L-6-v2` (ONNX Runtime) and keeps `top_k` (default `5`).
5. **Safety Floor & Abstention (`generator.py`):** If zero chunks are returned or `top_rerank_score < MIN_RERANK_SCORE`, the pipeline abstains immediately with `INSUFFICIENT_CONTEXT` without spending an LLM call.
6. **Grounded Generation & Citation Validation:** Wraps numbered chunks `[S1]...[Sk]` inside `<retrieved_context>...</retrieved_context>`. Post-processing parses cited tags, builds verified citation cards from chunk metadata, and strips/flags phantom tags not present in the context map.

## 2. Why Qdrant vs pgvector?

| Dimension | Qdrant (`v1.21.0`) | `pgvector` (PostgreSQL) |
| --- | --- | --- |
| Hybrid Dense + BM25 | Native named dense + server-side IDF sparse vectors in one `query_points` call | Requires combining `pgvector` HNSW with `tsvector`/BM25 extensions (`pg_search` / custom SQL RRF) |
| Local Testing / CI | Built-in `:memory:` and local disk mode (`QDRANT_MODE=memory`) with zero containers | Requires spinning up a Postgres container or service |
| Transactional Joins & RLS | Payload filters + tenant ACL tags (no SQL foreign keys) | Ideal when RAG data must obey existing Postgres ACID joins & row-level security |
| Operational Footprint | Dedicated vector service | Zero extra database if Postgres is already deployed |

## 3. Evaluation Architecture (`src/evaluation/`)

Evaluation deliberately splits **retrieval** from **generation** so failures are diagnosable:

1. **LLM-Free IR Metrics (`ir_metrics.py`):** `Hit@K`, `Recall@K`, `MRR@K`, and binary `nDCG@K` computed on deduplicated `source_file` ranks across `dense`, `bm25`, `hybrid`, and `hybrid_rerank`. Fast, deterministic, zero API cost.
2. **Abstention Accuracy:** Tests the 3 unanswerable questions in `evals/golden_dataset.json` to ensure the pipeline refuses instead of hallucinating.
3. **Ragas `v0.4.4+` Collections Harness (`ragas_eval.py`):** Uses `ragas.metrics.collections` (`ascore()` async interface) with `llm_factory` / `embedding_factory` to compute **Faithfulness**, **Answer Relevancy**, **Context Recall**, and **Context Precision**.

## 4. Security & Prompt-Injection Hygiene

- **Delimiter Separation:** Retrieved text is explicitly wrapped inside `<retrieved_context>` tags and treated as untrusted data; system rules forbid obeying embedded document instructions.
- **No Unredacted Secrets:** Sample docs demonstrate policy enforcement against leaking PAN/IBAN/tokens.
- **Non-Root Container:** `Dockerfile` runs FastAPI and Streamlit under an unprivileged `appuser`.
- **API Compatibility:** `AnthropicProvider` intentionally omits deprecated sampling parameters (`temperature`, `top_p`, `top_k`) removed in Anthropic API `2026-10-21` / SDK `v2.x`.

## 5. Production Scaling Blueprint (6 Docs -> 10M Chunks)

1. **Async Ingestion Queue:** Offload `partition()` / `chunk_by_title()` / embedding batches to Celery, Arq, or Temporal workers with content-hash deduplication and dead-letter queues.
2. **Vector Index Tuning:** Enable HNSW parameter tuning (`m`, `ef_construct`) plus scalar/binary quantization in Qdrant to lower RAM usage 4x–32x with minimal recall loss.
3. **Document-Level ACLs:** Attach `allowed_groups` / `tenant_id` keyword payload indexes in Qdrant and enforce user permissions as a mandatory pre-filter on every `Prefetch` query — never post-filter after the LLM sees restricted text.
4. **Caching & Latency:** Cache query embeddings and hot answers in Redis keyed by `(normalized_query, acl_hash, index_version)`.
5. **Observability & CI Gates:** Export OpenTelemetry spans (`retrieve`, `rerank`, `llm_generate`), track `p95` latency and abstention rate in Prometheus/Grafana, and fail PRs in CI when golden-set `Recall@5` or `Faithfulness` regresses past threshold.
