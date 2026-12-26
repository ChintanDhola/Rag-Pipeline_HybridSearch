"""CLI script to ingest internal documents into Qdrant.

Example:
    python scripts/ingest.py --input data/sample_docs --reset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.embeddings.fastembed_provider import FastEmbedBM25, FastEmbedDense
from src.ingestion.pipeline import IngestionPipeline
from src.logging_config import configure_logging
from src.vectorstore.qdrant_store import QdrantHybridStore, build_qdrant_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into hybrid Qdrant store.")
    parser.add_argument("--input", default="data/sample_docs", help="File or directory to ingest")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate collection first")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)

    dense = FastEmbedDense(settings.dense_model, cache_dir=settings.fastembed_cache_dir)
    sparse = FastEmbedBM25(settings.sparse_model, cache_dir=settings.fastembed_cache_dir)
    store = QdrantHybridStore(
        client=build_qdrant_client(settings),
        collection_name=settings.qdrant_collection,
        dense_dim=dense.dimension,
        fusion_method=settings.fusion_method,
    )
    pipeline = IngestionPipeline(settings, dense, sparse, store)
    result = pipeline.run(args.input, reset_collection=args.reset)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
