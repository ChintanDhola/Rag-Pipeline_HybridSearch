"""Interactive Streamlit console for exploring Hybrid Search, Reranking, and Citations."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG Pipeline with Hybrid Search",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Enterprise RAG Pipeline with Hybrid Search")
st.caption("Unstructured Ingestion · Qdrant (Dense + BM25 RRF) · Cross-Encoder Reranking · Grounded Citations")

with st.sidebar:
    st.header("Retrieval Controls")
    mode = st.selectbox(
        "Retrieval Mode",
        options=["hybrid_rerank", "hybrid", "dense", "bm25"],
        index=0,
        help="Compare pure Dense, pure BM25, Qdrant RRF Hybrid, and Cross-Encoder Reranking side-by-side.",
    )
    top_k = st.slider("Top-K Chunks to LLM", min_value=1, max_value=10, value=5)
    source_filter = st.text_input("Optional Source Filename Filter", placeholder="e.g. incident_response_runbook.md")
    st.divider()

    if st.button("Refresh Index Stats", use_container_width=True):
        st.session_state.pop("stats_cache", None)

    if "stats_cache" not in st.session_state:
        try:
            r = httpx.get(f"{API_URL}/stats", timeout=5.0)
            st.session_state["stats_cache"] = r.json() if r.status_code == 200 else None
        except Exception:
            st.session_state["stats_cache"] = None

    stats = st.session_state.get("stats_cache")
    if stats:
        st.metric("Indexed Chunks", stats["points_count"])
        st.caption(f"Collection: `{stats['collection']}` ({stats['qdrant_mode']})")
        st.caption(f"Dense: `{stats['dense_model']}`")
        st.caption(f"Sparse: `{stats['sparse_model']}`")
        st.caption(f"Reranker: `{stats['reranker_model']}`")
        with st.expander(f"Indexed Files ({len(stats['indexed_files'])})"):
            for f in stats["indexed_files"]:
                st.write(f"- `{f}`")
    else:
        st.warning(f"API unreachable at `{API_URL}`. Start FastAPI first.")
UPLOAD_TYPES = ["pdf", "md", "txt", "html", "htm", "docx", "pptx", "csv", "rst"]

with st.expander("Upload Documents", expanded=True):
    nonce = st.session_state.get("uploader_nonce", 0)
    uploaded_files = st.file_uploader(
        "Drop one or more files here to index them directly into Qdrant",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key=f"doc_uploader_{nonce}",
    )
    col_opt, col_btn = st.columns([2, 1])
    replace_existing = col_opt.checkbox(
        "Replace existing indexed documents",
        value=False,
        help="Leave unchecked to add to your current documents. Check to clear Qdrant first.",
    )
    upload_clicked = col_btn.button(
        "Upload & Index",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if upload_clicked and uploaded_files:
        multipart_files = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in uploaded_files
        ]
        form_data = {"reset_collection": str(replace_existing).lower()}
        with st.spinner("Uploading, chunking, embedding, and indexing into Qdrant..."):
            try:
                up_resp = httpx.post(
                    f"{API_URL}/ingest/upload",
                    files=multipart_files,
                    data=form_data,
                    timeout=180.0,
                )
                up_resp.raise_for_status()
                result = up_resp.json()
            except httpx.HTTPStatusError as exc:
                try:
                    detail = exc.response.json().get("detail", str(exc))
                except ValueError:
                    detail = str(exc)
                st.error(f"Upload failed: {detail}")
                st.stop()
            except Exception as exc:
                st.error(f"Upload failed: {exc}")
                st.stop()

        skipped = result.get("skipped_files") or []
        summary = (
            f"Indexed {result['chunks_indexed']} chunks from "
            f"{result['documents_processed']} file(s) in {result['duration_ms']:.0f} ms."
        )
        if skipped:
            st.session_state["upload_feedback"] = (
                "warning",
                f"{summary} Skipped: {', '.join(skipped)}",
            )
        else:
            st.session_state["upload_feedback"] = ("success", summary)

        # Refresh sidebar stats and clear selected files so they aren't re-uploaded accidentally
        st.session_state.pop("stats_cache", None)
        st.session_state["uploader_nonce"] = nonce + 1
        st.rerun()

    feedback = st.session_state.pop("upload_feedback", None)
    if feedback:
        level, message = feedback
        if level == "success":
            st.success(message)
        else:
            st.warning(message)

st.markdown("#### Quick Test Prompts")
sample_cols = st.columns(3)
sample_qs = [
    "What should engineers do when ERR-PG-4029 spikes?",
    "When am I barred from shipping normal code updates to production?",
    "What is NovaPay's annual bonus percentage for senior staff engineers?",
]
for col, sq in zip(sample_cols, sample_qs, strict=True):
    if col.button(sq, use_container_width=True):
        st.session_state["prefill_q"] = sq

question = st.text_area(
    "Ask a question over internal company docs:",
    value=st.session_state.get("prefill_q", ""),
    height=90,
    placeholder="e.g. Which expense code covers Deutsche Bahn tickets and when is 1st class allowed?",
)

if st.button("Search & Answer", type="primary", disabled=not question.strip()):
    payload = {
        "question": question.strip(),
        "mode": mode,
        "top_k": top_k,
        "source_filter": source_filter.strip() or None,
        "include_debug_chunks": True,
    }
    with st.spinner("Running hybrid retrieval, reranking, and grounded generation..."):
        try:
            resp = httpx.post(f"{API_URL}/query", json=payload, timeout=180.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    col_ans, col_meta = st.columns([2.2, 1])
    with col_ans:
        if data["abstained"]:
            st.warning(data["answer"])
        else:
            st.markdown("### Answer")
            st.markdown(data["answer"])
        for w in data.get("warnings", []):
            st.info(f"⚠️ {w}")

    with col_meta:
        st.markdown("### Pipeline Telemetry")
        lat = data["latency"]
        st.metric("Total Latency", f"{lat['total_ms']:.0f} ms")
        st.caption(
            f"Retrieval: **{lat['retrieval_ms']:.1f} ms** · "
            f"Rerank: **{lat['rerank_ms']:.1f} ms** · "
            f"LLM: **{lat['generation_ms']:.1f} ms**"
        )
        st.caption(f"Mode: `{data['retrieval_mode']}` · Model: `{data['llm_provider']}/{data['llm_model']}`")

    if data["citations"]:
        st.markdown("### Verified Citations")
        for cite in data["citations"]:
            page = f" · p.{cite['page_number']}" if cite.get("page_number") else ""
            sec = f" · {cite['section_title']}" if cite.get("section_title") else ""
            with st.expander(f"{cite['citation_id']} {cite['source_file']}{page}{sec} (score: {cite['score']:.4f})"):
                st.write(cite["excerpt"])

    if data.get("retrieved_chunks"):
        with st.expander("Inspect Raw Retrieval & Fusion Ranks (Debug Trace)"):
            for i, ch in enumerate(data["retrieved_chunks"], start=1):
                st.markdown(
                    f"**#{i} — `{ch['source_file']}`** | "
                    f"score=`{ch['score']:.4f}` | "
                    f"dense_rank=`{ch.get('dense_rank')}` | "
                    f"bm25_rank=`{ch.get('sparse_rank')}` | "
                    f"rerank=`{ch.get('rerank_score')}`"
                )
                st.code(ch["content"][:500], language="text")
