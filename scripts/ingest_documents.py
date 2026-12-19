## @file ingest_documents.py
#  @brief Ingest documents from a folder (default: the sample documents) into the knowledge base.
#  @details The module docstring below is the --help text, so it stays a plain docstring.
#  @author nitya
"""Ingest documents from a folder (defaults to the synthetic sample documents).

Uses the same IngestionPipeline as the API. Note: in embedded Qdrant mode only one process
can open the store, so stop the API first or run Qdrant as a server (QDRANT_URL).

Usage:
    python scripts/ingest_documents.py                    # sample documents
    python scripts/ingest_documents.py --path my_docs/ --category finance --force
    python scripts/ingest_documents.py --prune            # also remove documents no longer in the folder

Files in sub-folders get the first sub-folder name as their category (for example
``sample_documents/technology/api_standards.md`` -> ``technology``) unless --category is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.dependencies import AppContainer  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import AppError  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.services.document_service import DocumentService  # noqa: E402


def main() -> int:
    """!
    @brief Parse the arguments, optionally prune removed files, ingest every file and print a corpus summary.
    @return Exit code: 0 on success, 1 if no files were found or any file failed.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", type=Path, default=None, help="File or folder to ingest")
    parser.add_argument("--category", default=None, help="Category for all files (default: sub-folder name)")
    parser.add_argument("--force", action="store_true", help="Re-ingest identical documents")
    parser.add_argument(
        "--prune", action="store_true", help="Delete indexed documents whose file name is not in the folder"
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    target = args.path or settings.resolve(settings.sample_documents_dir)
    files = [(target, None)] if target.is_file() else DocumentService.folder_files(target, settings.allowed_extensions)
    if not files:
        print(f"No supported files found in {target}")
        return 1

    container = AppContainer(settings)
    failures = 0
    try:
        if args.prune:
            keep = {path.name for path, _ in files}
            for doc in container.document_service.list_documents():
                if doc["name"] not in keep:
                    container.document_service.delete(doc["document_id"])
                    print(f"[  removed] {doc['name']}")
        for path, folder_category in files:
            try:
                category = args.category or folder_category
                result = container.document_service.ingest_path(path, category=category, force=args.force)
                print(f"[{result.status:>9}] {path.name}: {result.message}")
            except AppError as exc:
                failures += 1
                print(f"[   failed] {path.name}: {exc.message}")
        stats = container.graph.stats()
        print(f"\nCorpus: {container.documents.stats()} | graph: {stats['nodes']} nodes, {stats['edges']} edges")
    finally:
        container.close()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
