"""Document partitioning via Unstructured with boilerplate element filtering."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".md", ".txt", ".html", ".htm", ".pdf", ".docx", ".pptx", ".csv", ".rst"}
BOILERPLATE_CATEGORIES = {"Header", "Footer", "PageNumber"}


def discover_documents(input_path: str | Path) -> list[Path]:
    """Return sorted list of supported document paths from a file or directory."""
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")
    if target.is_file():
        return [target] if target.suffix.lower() in SUPPORTED_EXTENSIONS else []
    files = [
        p for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


def _load_pdf_with_pypdf(file_path: Path) -> list[Any]:
    """Lightweight fallback for digital-text PDFs when unstructured[pdf] is absent."""
    from pypdf import PdfReader
    from unstructured.documents.elements import ElementMetadata, NarrativeText

    reader = PdfReader(str(file_path))
    elements: list[Any] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for block in text.split("\n\n"):
            cleaned = block.strip()
            if cleaned:
                elements.append(
                    NarrativeText(
                        text=cleaned,
                        metadata=ElementMetadata(
                            filename=file_path.name,
                            page_number=page_num,
                        ),
                    )
                )
    logger.info("Parsed %s via pypdf fallback: %d elements", file_path.name, len(elements))
    return elements


def load_elements(file_path: Path, pdf_strategy: str = "fast") -> list[Any]:
    """Partition a document into typed Unstructured elements and drop boilerplate.

    Uses `pypdf` as a fallback for digital-text PDFs if `unstructured[pdf]` is not installed.
    """
    from unstructured.partition.auto import partition

    kwargs: dict[str, Any] = {"filename": str(file_path)}
    if file_path.suffix.lower() == ".pdf":
        kwargs["strategy"] = pdf_strategy

    try:
        raw_elements = partition(**kwargs)
    except ImportError as exc:
        if file_path.suffix.lower() == ".pdf" and pdf_strategy == "fast":
            logger.warning("Unstructured PDF extras missing (%s); falling back to pypdf", exc)
            return _load_pdf_with_pypdf(file_path)
        raise

    filtered = [
        el for el in raw_elements
        if getattr(el, "category", None) not in BOILERPLATE_CATEGORIES
        and str(el).strip()
    ]
    dropped = len(raw_elements) - len(filtered)
    logger.info(
        "Partitioned %s: kept %d elements (dropped %d boilerplate/empty)",
        file_path.name,
        len(filtered),
        dropped,
    )
    return filtered