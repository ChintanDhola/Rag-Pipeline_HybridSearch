"""Title-aware chunking with deterministic SHA-256 / UUIDv5 chunk identifiers."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from src.schemas import DocumentChunk

_NAMESPACE = uuid.UUID("6f9e4c2a-3a8d-4b5e-9c1f-2e7b4a0d8f11")


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def make_chunk_id(source_file: str, chunk_index: int, content_hash: str) -> str:
    """Deterministic UUIDv5 point ID so re-ingestion updates in place without duplicates."""
    key = f"{source_file}::{chunk_index}::{content_hash[:16]}"
    return str(uuid.uuid5(_NAMESPACE, key))


def chunk_elements(
    elements: list[Any],
    source_path: Path,
    *,
    max_characters: int = 1000,
    new_after_n_chars: int = 800,
    combine_text_under_n_chars: int = 200,
    overlap: int = 100,
    multipage_sections: bool = False,
) -> list[DocumentChunk]:
    """Group Unstructured elements by heading boundaries into citation-ready chunks."""
    if not elements:
        return []

    from unstructured.chunking.title import chunk_by_title

    raw_chunks = chunk_by_title(
        elements,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        combine_text_under_n_chars=combine_text_under_n_chars,
        overlap=overlap,
        multipage_sections=multipage_sections,
    )

    source_file = source_path.name
    results: list[DocumentChunk] = []

    for idx, ch in enumerate(raw_chunks):
        text = str(ch).strip()
        if not text:
            continue

        meta = getattr(ch, "metadata", None)
        page_number = getattr(meta, "page_number", None) if meta else None
        orig_elements = getattr(meta, "orig_elements", None) if meta else None

        section_title: str | None = None
        element_types: list[str] = []
        if orig_elements:
            for el in orig_elements:
                cat = getattr(el, "category", None)
                if cat:
                    element_types.append(cat)
                if section_title is None and cat == "Title":
                    section_title = str(el).strip()[:120]

        if section_title is None:
            first_line = text.splitlines()[0].strip().lstrip("#").strip()
            if 2 <= len(first_line) <= 100:
                section_title = first_line

        content_hash = compute_content_hash(text)
        chunk_id = make_chunk_id(source_file, idx, content_hash)

        results.append(
            DocumentChunk(
                chunk_id=chunk_id,
                content=text,
                source_file=source_file,
                source_path=str(source_path),
                page_number=page_number,
                section_title=section_title,
                chunk_index=idx,
                element_types=sorted(set(element_types)),
                content_hash=content_hash,
                metadata={
                    "file_ext": source_path.suffix.lower(),
                    "char_count": len(text),
                },
            )
        )

    return results
