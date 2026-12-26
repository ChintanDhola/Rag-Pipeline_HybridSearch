# Interview Prep & Engineering Trade-Offs

Use this guide to explain design choices, trade-offs, and debugging workflows crisply in AI Engineering interviews.

## 1. Why Hybrid Search instead of just a bigger dense embedding model?
Dense embeddings compress text into fixed-width semantic vectors, which excel at paraphrased questions (*"When am I barred from shipping normal code updates?"* -> deployment freeze policy) but blur exact rare identifiers (`ERR-PG-4029`, `NP-SEC-204`, `EXP-TRV-05`, part SKUs). BM25 gives exact lexical TF-IDF matching. Combining both recovers high recall across both natural-language and exact-code queries.

## 2. Why Reciprocal Rank Fusion (RRF) over weighted linear score blending?
Cosine similarity lives in a bounded range (typically `0.4–0.9`), while BM25 scores are unbounded and vary strongly with query length. Linearly summing raw scores (`alpha * dense + (1 - alpha) * bm25`) breaks whenever query characteristics shift. RRF operates purely on **rank position**:

$$\text{RRF}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d) + 1}$$

making fusion scale-invariant without per-corpus min-max calibration. Qdrant also lets you benchmark `DBSF` (Distribution-Based Score Fusion) via `FUSION_METHOD=dbsf` against the same golden eval set.

## 3. Why add a Cross-Encoder Reranker after Hybrid Fusion?
Bi-encoders encode query and chunk independently — fast and ANN-indexable, but blind to fine-grained cross-token interaction between query terms and negated/conditional clauses in a document. A cross-encoder feeds `(query, chunk)` together through full self-attention, yielding much sharper ranking precision. It's too slow over millions of documents, so running it over the top 25 fused candidates gives the best accuracy/latency trade-off before spending LLM context tokens.

## 4. Why Qdrant instead of pgvector?
- **Choose Qdrant** for a standalone search/RAG microservice: native named dense + IDF sparse BM25 + RRF inside one `query_points()` call, rich payload pre-filtering, and embedded `:memory:` mode for fast deterministic CI tests.
- **Choose pgvector** when the dataset is smaller and already lives in PostgreSQL with strict transactional joins, foreign keys, or row-level security policies.

## 5. How do you diagnose a bad RAG answer systematically?
Never blindly tweak the prompt first. Read component metrics in order:
1. **Low `Context Recall` / `Recall@K`:** Ingestion, boilerplate noise, chunk boundaries, embedding mismatch, or `prefetch_limit` too small.
2. **High `Context Recall`, low `Context Precision` / `MRR@K`:** Ranking problem — tune RRF weights, chunk size, or swap to a stronger/multilingual reranker (e.g., `jinaai/jina-reranker-v2-base-multilingual` for German/English docs).
3. **High retrieval scores, low `Faithfulness`:** Generation hallucination — tighten grounding prompt, verify inline citations, lower abstention tolerance, or inspect conflicting chunks.

## 6. How do you handle unanswerable queries and prompt injection?
- **Safe abstention:** Pre-LLM rerank score floor (`MIN_RERANK_SCORE`) plus explicit `INSUFFICIENT_CONTEXT` rule, validated against the 3 unanswerable QA pairs in `evals/golden_dataset.json`.
- **Prompt-injection defense:** Untrusted chunks are wrapped inside `<retrieved_context>...</retrieved_context>` tags with explicit instructions to ignore commands inside retrieved text.
- **Phantom citation guard:** Post-generation regex validates every `[S#]` tag against `source_map` and warns/drops hallucinated IDs.

## 7. What would you improve next in v2?
- Multi-hop / query rewriting (HyDE or sub-query decomposition) for complex cross-document questions.
- Incremental file-watcher ingestion using content hashes to re-embed only modified chunks.
- Pre-retrieval RBAC/ACL filtering via Qdrant keyword payload indexes (`allowed_groups`).
- OpenTelemetry traces + Prometheus latency histograms + CI eval regression gates on PRs.
