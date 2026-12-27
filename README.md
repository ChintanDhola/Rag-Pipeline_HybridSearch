# RAG Pipeline with Hybrid Search

[![CI](https://github.com/ChintanDhola/Rag-Pipeline_HybridSearch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ChintanDhola/Rag-Pipeline_HybridSearch/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Production-grade Retrieval-Augmented Generation (RAG) system for answering questions over internal company documentation (`.md`, `.html`, `.txt`, `.pdf`) with **grounded answers, verified inline citations, safe abstention, and automated evaluation**.

Built with **Unstructured**, **Qdrant (Dense + BM25 + RRF/DBSF)**, **ONNX Cross-Encoder Reranking**, **FastAPI**, **Streamlit**, **Anthropic / OpenAI / Ollama**, and **Ragas v0.4.4+**.

## Architecture

![Hybrid RAG Pipeline Architecture](docs/images/architecture.png)

```mermaid
flowchart LR
    subgraph Ingestion ["Offline Ingestion Pipeline"]
        D["Internal Docs\n(MD, HTML, TXT, PDF)"] --> U["Unstructured\npartition() + Boilerplate Filter"]
        U --> C["chunk_by_title()\nDeterministic UUIDv5 IDs"]
        C --> E1["FastEmbed Dense\nBAAI/bge-small-en-v1.5"]
        C --> E2["FastEmbed Sparse\nQdrant/bm25"]
        E1 --> Q[("Qdrant v1.21\nNamed Vectors + IDF")]
        E2 --> Q
    end

    subgraph Online ["Online Query Pipeline"]
        QU["User Question"] --> QE1["Dense Query Vector"]
        QU --> QE2["BM25 Sparse Query"]
        QE1 --> PF["Qdrant Prefetch x2\n+ FusionQuery (RRF / DBSF)"]
        QE2 --> PF
        Q --> PF
        PF --> RR["Cross-Encoder Reranker\nXenova/ms-marco-MiniLM-L-6-v2"]
        RR --> G{"Score >= Floor?\nStrict Context Block"}
        G -- "No" --> AB["Safe Abstention\nINSUFFICIENT_CONTEXT"]
        G -- "Yes" --> LLM["LLM Provider\nClaude / OpenAI / Ollama"]
        LLM --> CV["Citation Validator\nStrip Phantom [S#] Tags"]
        CV --> RES["FastAPI + Streamlit UI\nCited Answer + Latency Trace"]
    end

    subgraph Evals ["Evaluation Harness"]
        GD["evals/golden_dataset.json\n20 Curated QA Pairs"] --> IR["IR Ablation (No API Key)\nHit@K, Recall@K, MRR@K, nDCG@K"]
        GD --> RG["Ragas v0.4.4+ Collections\nFaithfulness, Relevancy,\nContext Precision & Recall"]
    end
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the deep dive on Qdrant schema, RRF math, security hygiene, and scaling from 6 documents to 10 million chunks, and [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md) for interview walkthrough notes.

## Why This Pipeline Goes Beyond a Naive PDF Chatbot

- **Hybrid Retrieval (Dense + BM25):** Dense vectors handle paraphrased questions, while BM25 sparse vectors catch exact error codes (`ERR-PG-4029`), ticket IDs (`NP-SEC-204`), and expense codes (`EXP-TRV-05`) that embeddings often dilute.
- **Reciprocal Rank Fusion (RRF):** Combines cosine similarity and unbounded BM25 scores without fragile manual scale tuning:

  $$\text{RRF}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d) + 1}$$

- **Cross-Encoder Reranking:** Jointly rescores top candidate chunks with the query to promote the exact supporting passage into top-K before spending LLM context tokens.
- **Citation Integrity & Abstention:** Prompt enforces inline `[S1]` tags inside `<retrieved_context>` delimiters (prompt-injection defense). Post-processing maps tags to real chunk metadata and flags phantom citations. Low rerank scores or unsupported queries trigger `INSUFFICIENT_CONTEXT`.
- **Idempotent Ingestion:** Deterministic UUIDv5 IDs derived from `(source_file, chunk_index, content_hash)` allow safe re-ingestion without duplicate vectors.
- **Automated Ablation + Ragas Evals:** Compare `dense`, `bm25`, `hybrid`, and `hybrid_rerank` side-by-side before trusting any chunking or model change.

## Tech Stack & Design Decisions

| Layer | Choice | Alternative Considered | Why Chosen |
| --- | --- | --- | --- |
| Ingestion | Unstructured `v0.27.40` | Fixed character splitter / Docling | Typed elements (`Title`, `Table`, `ListItem`), `Header`/`Footer` filtering, multi-format parsing |
| Vector Store | Qdrant `v1.21.0` | pgvector | Native named dense + IDF sparse BM25 + RRF inside one `query_points` call; `:memory:` mode for CI |
| Embeddings / Rerank | FastEmbed ONNX | PyTorch SentenceTransformers | Lightweight CPU inference, zero GPU needed, MIT/Apache-2.0 models |
| LLM Layer | Anthropic / OpenAI / Ollama | Single hardcoded SDK | Provider abstraction; Anthropic SDK v2.x-safe (no `temperature` arg) + `mock` offline mode |
| Evaluation | Pure-Python IR + Ragas `v0.4.4+` | Manual spot checks | Separates retrieval failures (`Recall@K`, `nDCG@K`) from generation failures (`Faithfulness`) |

## Project Structure

```text
rag-pipeline-hybrid-search/
├── .github/workflows/ci.yml        # Ruff lint, pytest unit suite, Docker build validation
├── data/sample_docs/               # 6 realistic NovaPay internal docs (MD, HTML, TXT, PDF)
├── docs/
│   ├── ARCHITECTURE.md             # Deep-dive system design & scaling blueprint
│   ├── INTERVIEW_PREP.md           # High-signal engineering trade-offs & Q&A
│   └── images/architecture.png     # Rendered architecture diagram
├── evals/
│   ├── golden_dataset.json         # 20 curated QA pairs (17 answerable + 3 unanswerable)
│   └── results/.gitkeep
├── scripts/
│   ├── generate_sample_pdf.py      # Reproduces data/sample_docs/architecture_decisions_adr.pdf
│   ├── ingest.py                   # CLI ingestion into Qdrant
│   ├── plot_results.py             # Generates ablation & Ragas Matplotlib charts
│   ├── run_eval.py                 # 4-mode IR ablation + optional Ragas v0.4.4+ runner
│   └── setup.ps1                   # Windows PowerShell bootstrap script
├── src/
│   ├── api/                        # FastAPI app factory, middleware, ASGI entry point
│   ├── embeddings/                 # Dense, BM25 sparse, and cross-encoder FastEmbed providers
│   ├── evaluation/                 # Hit@K/Recall@K/MRR@K/nDCG@K + Ragas v0.4.4+ harness
│   ├── generation/                 # Prompt-injection-hardened prompts, LLM providers, citations
│   ├── ingestion/                  # Unstructured loader, title-aware chunker, pipeline
│   ├── retrieval/                  # Weighted RRF utility & multi-mode HybridRetriever
│   ├── vectorstore/                # QdrantHybridStore (remote / local / memory)
│   ├── config.py                   # Pydantic Settings (.env)
│   ├── logging_config.py           # Structured JSON logger with X-Request-ID
│   └── schemas.py                  # Shared Pydantic v2 API contracts
├── tests/                          # Fast deterministic pytest suite (zero API keys needed)
├── ui/app.py                       # Interactive Streamlit demo & debug trace UI
├── Dockerfile                      # Multi-stage non-root image (optional PDF OCR build arg)
├── docker-compose.yml              # Qdrant + FastAPI + Streamlit stack
├── Makefile                        # Developer task shortcuts
├── pyproject.toml                  # Ruff & pytest configuration
├── requirements.txt                # Core runtime deps
└── requirements-eval.txt           # Optional Ragas v0.4.4+ eval deps
```

## Quickstart

### Windows (PowerShell)

```powershell
.\scripts\setup.ps1
docker compose up -d qdrant
python scripts/ingest.py --input data/sample_docs --reset
uvicorn src.api.app_entry:app --reload
# In a second terminal:
streamlit run ui/app.py
```

### macOS / Linux / Full Docker Compose

```bash
cp .env.example .env  # add ANTHROPIC_API_KEY or OPENAI_API_KEY
docker compose up -d --build
docker compose exec api python scripts/ingest.py --input data/sample_docs --reset
```

- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Streamlit Demo UI:** `http://localhost:8501`
- **Qdrant Dashboard:** `http://localhost:6333/dashboard`

## Running Evaluations & Generating Charts

```bash
# 1. Zero-API-key retrieval ablation (Dense vs BM25 vs Hybrid RRF vs Hybrid+Rerank)
python scripts/run_eval.py --k 5

# 2. Full Ragas v0.4.4+ LLM-judge suite
pip install -r requirements-eval.txt
python scripts/run_eval.py --k 5 --with-ragas --ragas-mode hybrid_rerank

# 3. Generate benchmark charts into docs/images/
python scripts/plot_results.py --input evals/results/latest_eval.json
```

### Evaluation Results (`k=5`, NovaPay Sample Corpus — 17 Answerable + 3 Unanswerable)



| Mode | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | Avg Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| `dense` | 1.000 | 1.000 | 1.000 | 1.000 | 27.7 |
| `bm25` | 1.000 | 1.000 | 0.922 | 0.936 | 18.6 |
| `hybrid` (RRF) | 1.000 | 1.000 | 0.971 | 0.974 | 47.6 |
| `hybrid_rerank` | 1.000 | 1.000 | 0.971 | 0.974 | 431.2 |

## API Endpoints

- `GET /health` — Qdrant connectivity, collection presence, LLM provider, version
- `GET /stats` — Indexed point count, active models, indexed filenames
- `POST /ingest` — Trigger document ingestion (`input_path`, `reset_collection`)
- `POST /query` — Run retrieval (`dense` | `bm25` | `hybrid` | `hybrid_rerank`), optional `source_filter`, returns grounded answer, verified citations, latency breakdown, and debug ranks
- `POST /ingest/upload` — Upload one or more documents directly from the Streamlit UI or HTTP client (`multipart/form-data`, optional `reset_collection=true`)

## License

MIT — see [LICENSE](LICENSE).
