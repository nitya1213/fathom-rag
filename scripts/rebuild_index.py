## @file rebuild_index.py
#  @brief Rebuild vectors and the knowledge graph from stored documents.
#  @details The module docstring below is the --help text, so it stays a plain docstring.
#  @author nitya
"""Rebuild vectors and the knowledge graph from stored documents.

Use after changing the embedding model (``--recreate``) or chunking settings (``--rechunk``).

Usage:
    python scripts/rebuild_index.py                 # re-embed all documents
    python scripts/rebuild_index.py --recreate      # drop + recreate the Qdrant collection first
    python scripts/rebuild_index.py --rechunk       # re-parse stored files with current chunk settings
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.dependencies import AppContainer  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import VectorStoreError  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402


def main() -> int:
    """!
    @brief Parse the arguments and re-index all stored documents.
    @details --recreate also implies --rechunk.
    @return Exit code: 0 on success, 1 if any document failed.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recreate", action="store_true", help="Recreate the vector collection")
    parser.add_argument("--rechunk", action="store_true", help="Re-chunk documents from stored files")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    if args.recreate:
        # The collection may have the wrong dimension, which AppContainer would reject; drop it first.
        _drop_collection(settings)
    container = AppContainer(settings)
    try:
        result = container.document_service.reindex(None, recreate=args.recreate, rechunk=args.rechunk or args.recreate)
        print(f"Re-indexed {len(result['reindexed'])} document(s) in {result['duration_ms']} ms")
        for failure in result["failed"]:
            print(f"  failed: {failure['document_id']}: {failure['error']}")
        return 1 if result["failed"] else 0
    finally:
        container.close()


def _drop_collection(settings) -> None:
    """!
    @brief Delete the Qdrant collection, connecting to the server (QDRANT_URL) or the embedded store.
    @param settings Application settings.
    @throws VectorStoreError If the collection cannot be dropped.
    """
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        client = QdrantClient(url=settings.qdrant_url, api_key=key)
    else:
        client = QdrantClient(path=str(settings.qdrant_storage_path))
    try:
        if client.collection_exists(settings.qdrant_collection):
            client.delete_collection(settings.qdrant_collection)
    except Exception as exc:  # pragma: no cover - surfaced to the user
        raise VectorStoreError(f"Could not drop collection: {exc}") from exc
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
