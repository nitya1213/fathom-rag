## @file evaluate_rag.py
#  @brief Run the RAG evaluation suite and write JSON + Markdown reports.
#  @details The module docstring below is the --help text, so it stays a plain docstring.
#  @author nitya
"""Run the RAG evaluation suite and write JSON + Markdown reports.

Results are written to data/evaluation_results/ (latest.json, latest_report.md and a
timestamped JSON) and stored in SQLite so the UI/API can display them.

Usage:
    python scripts/evaluate_rag.py                      # all retrieval configs + answer pipelines
    python scripts/evaluate_rag.py --retrieval-only --k 3
    python scripts/evaluate_rag.py --llm-judge          # optional, needs an LLM provider
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.dependencies import AppContainer  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.evaluation.evaluation_runner import render_markdown_report  # noqa: E402


def main() -> int:
    """!
    @brief Parse the arguments, run the evaluation and print the Markdown report.
    @return Exit code 0.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--llm-judge", action="store_true", help="Add LLM-as-a-judge scores (optional)")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Also copy the Markdown report here")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING", settings.log_json)
    container = AppContainer(settings)
    try:
        report = container.evaluation.run(
            k=args.k,
            include_answers=not args.retrieval_only,
            llm_judge=args.llm_judge,
            limit=args.limit,
            dataset_path=args.dataset,
        )
    finally:
        container.close()
    markdown = render_markdown_report(report)
    print(markdown)
    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
        print(f"Report written to {args.output}")
    print(f"Full results: {settings.evaluation_results_path / 'latest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
