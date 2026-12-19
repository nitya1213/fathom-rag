## @file validate_eval_dataset.py
#  @brief Validate the evaluation dataset against the documents and the structured dataset.
#  @details The module docstring below is the --help text, so it stays a plain docstring.
#  @author nitya
"""Validate the evaluation dataset against the documents and the structured dataset.

Checks (exit code 1 if any error):
* exactly 80 questions with the required category distribution, unique IDs and valid fields;
* every referenced document ID exists in the manifest and its file exists;
* every evidence excerpt is present in its document (after PDF/Markdown extraction) and in
  at least one chunk produced with the current chunk settings;
* multi-document and multi-hop questions use evidence from at least two documents, and no
  single document contains all of their evidence;
* unanswerable questions have no evidence and state the expected behaviour;
* analytics expected values are reproduced by the independent reference calculations and
  by the analytics engine.

It also reports how many questions need more than one document and more than one chunk.

Usage:
    python scripts/validate_eval_dataset.py
    python scripts/validate_eval_dataset.py --write-chunk-ids --write-analytics
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analytics_reference import REFERENCE, load  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.evaluation.dataset import (  # noqa: E402
    CATEGORY_COUNTS,
    DIFFICULTIES,
    MULTI_SOURCE_CATEGORIES,
    chunk_documents,
    load_eval_dataset,
    plain,
)
from app.services.analytics_service import AnalyticsService  # noqa: E402

## Required dataset size and minimum counts checked by validate().
TOTAL_QUESTIONS = 80
MIN_MULTI_DOCUMENT = 20
MIN_MULTI_CHUNK = 10
MIN_UNANSWERABLE = 5
MIN_ANALYTICS_QUESTIONS = 10


def _close(a: float, b: float, tolerance: float) -> bool:
    """!
    @brief Compare two numbers with an absolute tolerance.
    @param a First value.
    @param b Second value.
    @param tolerance Allowed absolute difference.
    @return True if the values match within the tolerance.
    """
    return math.isclose(a, b, abs_tol=tolerance, rel_tol=1e-9)


def validate(write_chunk_ids: bool = False, write_analytics: bool = False) -> int:
    """!
    @brief Run all dataset checks, print a summary with warnings and errors, and optionally write derived fields.
    @param write_chunk_ids Store relevant_chunk_ids (and the chunk settings) in the evaluation dataset.
    @param write_analytics Store the reference values as expected values in the analytics questions.
    @return Exit code: 0 if validation passed, 1 if there were errors.
    """
    settings = get_settings()
    dataset_path = settings.resolve(settings.evaluation_dataset_path)
    dataset = load_eval_dataset(dataset_path, ROOT)
    errors: list[str] = []
    warnings: list[str] = []

    # ---------------------------------------------------------------- structure
    questions = dataset.questions
    if len(questions) != TOTAL_QUESTIONS:
        errors.append(f"Expected {TOTAL_QUESTIONS} questions, found {len(questions)}.")
    ids = Counter(q.id for q in questions)
    errors += [f"Duplicate question id {qid}." for qid, n in ids.items() if n > 1]
    texts = Counter(plain(q.question) for q in questions)
    errors += [f"Duplicate question text: {t!r}." for t, n in texts.items() if n > 1]
    categories = Counter(q.category for q in questions)
    for category, expected in CATEGORY_COUNTS.items():
        if categories.get(category, 0) != expected:
            errors.append(f"Category '{category}': expected {expected}, found {categories.get(category, 0)}.")
    errors += [f"Unknown category '{c}'." for c in categories if c not in CATEGORY_COUNTS]

    for doc_id, meta in dataset.documents.items():
        if not (settings.resolve(settings.sample_documents_dir) / meta["file"]).exists():
            errors.append(f"Manifest document {doc_id} file not found: {meta['file']}")

    for q in questions:
        where = f"{q.id}:"
        if q.difficulty not in DIFFICULTIES:
            errors.append(f"{where} invalid difficulty '{q.difficulty}'.")
        if not q.question.strip() or not q.expected_answer.strip():
            errors.append(f"{where} question and expected_answer must not be empty.")
        unknown = [d for d in [*q.relevant_document_ids, *q.evidence_documents] if d not in dataset.documents]
        if unknown:
            errors.append(f"{where} unknown document ids {unknown}.")
        if not q.answerable:
            if q.category != "unanswerable":
                errors.append(f"{where} answerable=false but category is '{q.category}'.")
            if q.evidence or q.relevant_document_ids:
                errors.append(f"{where} unanswerable questions must not list evidence or relevant documents.")
            behavior = (q.expected_behavior or "").lower()
            if "decline" not in behavior or "sufficient evidence is unavailable" not in behavior:
                errors.append(
                    f"{where} unanswerable questions need an expected_behavior that says to decline because "
                    "sufficient evidence is unavailable."
                )
            continue
        if q.category == "unanswerable":
            errors.append(f"{where} category 'unanswerable' but answerable=true.")
        if q.is_analytics:
            if q.analytics_id not in dataset.analytics:
                errors.append(f"{where} analytics_id {q.analytics_id} not found in the analytics questions.")
            continue
        if not q.evidence:
            errors.append(f"{where} answerable document questions need evidence.")
        if set(q.relevant_document_ids) != q.evidence_documents:
            errors.append(
                f"{where} relevant_document_ids {sorted(q.relevant_document_ids)} differ from evidence documents "
                f"{sorted(q.evidence_documents)}."
            )
        if not q.answer_keywords:
            warnings.append(f"{where} no answer_keywords.")

    # ------------------------------------------------------------ evidence
    docs = chunk_documents(
        dataset,
        settings.resolve(settings.sample_documents_dir),
        settings.chunk_size,
        settings.chunk_overlap,
        settings.allowed_extensions,
        settings.max_upload_bytes,
    )
    doc_plain = {doc_id: plain(doc.text) for doc_id, doc in docs.items()}
    chunk_plain = {doc_id: [(c.chunk_id, plain(c.text)) for c in doc.chunks] for doc_id, doc in docs.items()}
    multi_document, multi_chunk = [], []
    for q in questions:
        if not q.evidence:
            continue
        chunk_ids: set[str] = set()
        for item in q.evidence:
            if item.doc_id not in docs:
                continue
            excerpt = plain(item.text)
            if excerpt not in doc_plain[item.doc_id]:
                errors.append(f"{q.id}: evidence not found in {item.doc_id}: {item.text!r}")
                continue
            matches = [cid for cid, text in chunk_plain[item.doc_id] if excerpt in text]
            if not matches:
                errors.append(f"{q.id}: evidence spans a chunk boundary in {item.doc_id}: {item.text!r}")
            chunk_ids.update(matches)
        if len(q.evidence_documents) >= 2:
            multi_document.append(q.id)
        if len(chunk_ids) >= 2:
            multi_chunk.append(q.id)
        if q.category in MULTI_SOURCE_CATEGORIES:
            if len(q.evidence_documents) < 2:
                errors.append(f"{q.id}: {q.category} questions need evidence from at least two documents.")
            for doc_id, text in doc_plain.items():
                if all(plain(e.text) in text for e in q.evidence):
                    errors.append(f"{q.id}: all evidence is contained in a single document ({doc_id}).")
        if write_chunk_ids:
            q.relevant_chunk_ids = sorted(chunk_ids)

    if len(multi_document) < MIN_MULTI_DOCUMENT:
        errors.append(f"Only {len(multi_document)} questions need several documents (minimum {MIN_MULTI_DOCUMENT}).")
    if len(multi_chunk) < MIN_MULTI_CHUNK:
        errors.append(f"Only {len(multi_chunk)} questions need several chunks (minimum {MIN_MULTI_CHUNK}).")
    unanswerable = [q for q in questions if not q.answerable]
    if len(unanswerable) < MIN_UNANSWERABLE:
        errors.append(f"Only {len(unanswerable)} unanswerable questions (minimum {MIN_UNANSWERABLE}).")

    # ------------------------------------------------------------ analytics
    analytics_path = ROOT / dataset.raw["analytics_questions"]
    analytics_raw = json.loads(analytics_path.read_text(encoding="utf-8"))
    csv_path = ROOT / analytics_raw["dataset"]
    df = load(csv_path)
    service = AnalyticsService(csv_path)
    tolerance = float(analytics_raw.get("tolerance", 0.01))
    if len(analytics_raw["questions"]) < MIN_ANALYTICS_QUESTIONS:
        errors.append(
            f"Only {len(analytics_raw['questions'])} analytics questions (minimum {MIN_ANALYTICS_QUESTIONS})."
        )
    engine_matches = 0
    for item in analytics_raw["questions"]:
        func = REFERENCE.get(item["id"])
        if func is None:
            errors.append(f"{item['id']}: no reference calculation.")
            continue
        value, label = func(df)
        if write_analytics:
            item["expected_value"] = value
            if label is not None:
                item["expected_label"] = label
        elif item.get("expected_value") is None or not _close(item["expected_value"], value, tolerance):
            errors.append(f"{item['id']}: stored expected_value {item.get('expected_value')} != reference {value}.")
        elif label is not None and item.get("expected_label") != label:
            errors.append(f"{item['id']}: stored expected_label {item.get('expected_label')} != reference {label}.")
        try:
            result = service.ask(item["question"])
            ok = result.value is not None and _close(result.value, value, tolerance)
            ok = ok and (label is None or str(label).lower() in result.summary.lower())
        except Exception as exc:  # report, do not abort the validation
            ok, result = False, None
            warnings.append(f"{item['id']}: analytics engine failed: {exc}")
        engine_matches += int(ok)
        if not ok and result is not None:
            warnings.append(
                f"{item['id']}: engine answer differs from reference {value} {label or ''}: {result.summary}"
            )

    # --------------------------------------------------------------- output
    if write_chunk_ids:
        raw = dataset.raw
        by_id = {q.id: q for q in questions}
        for item in raw["questions"]:
            item["relevant_chunk_ids"] = by_id[item["id"]].relevant_chunk_ids
        raw["chunking"] = {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap}
        dataset_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote relevant_chunk_ids to {dataset_path.relative_to(ROOT)}")
    if write_analytics:
        analytics_path.write_text(json.dumps(analytics_raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote expected analytics values to {analytics_path.relative_to(ROOT)}")

    print(f"Questions: {len(questions)} | categories: {dict(sorted(categories.items()))}")
    print(f"Domains: {dict(sorted(Counter(q.domain for q in questions).items()))}")
    print(f"Difficulty: {dict(sorted(Counter(q.difficulty for q in questions).items()))}")
    print(
        f"Documents in manifest: {len(dataset.documents)} | parsed: {len(docs)} | "
        f"chunks: {sum(len(d.chunks) for d in docs.values())}"
    )
    print(
        f"Need evidence from 2+ documents: {len(multi_document)} | from 2+ chunks: {len(multi_chunk)} | "
        f"unanswerable: {len(unanswerable)}"
    )
    print(
        f"Analytics questions: {len(analytics_raw['questions'])} | engine matches reference: "
        f"{engine_matches}/{len(analytics_raw['questions'])}"
    )
    for message in warnings:
        print(f"WARNING {message}")
    for message in errors:
        print(f"ERROR {message}")
    print("Validation passed." if not errors else f"Validation failed with {len(errors)} error(s).")
    return 1 if errors else 0


def main() -> int:
    """!
    @brief Parse the arguments and run validate().
    @return Exit code from validate().
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-chunk-ids", action="store_true", help="Store relevant_chunk_ids in the dataset")
    parser.add_argument("--write-analytics", action="store_true", help="Store reference analytics values")
    args = parser.parse_args()
    return validate(args.write_chunk_ids, args.write_analytics)


if __name__ == "__main__":
    raise SystemExit(main())
