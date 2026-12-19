"""!
@file evaluation_runner.py
@brief Evaluation runner: compares retrieval configurations and answer pipelines on a labelled set.
@details
Relevance labels come from the dataset's document manifest and verbatim evidence excerpts and
are resolved to the current document IDs and chunk IDs at run time, so the dataset stays valid
when chunking parameters change. All configurations are scored on the same questions against
the same labels.
@author nitya
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import PROJECT_ROOT, Settings
from app.core.exceptions import ValidationError
from app.core.logging import get_logger
from app.core.models import Chunk
from app.embeddings.embedding_service import EmbeddingService
from app.evaluation.answer_metrics import citation_correctness, context_relevance, keyword_recall, semantic_similarity
from app.evaluation.dataset import EvalDataset, EvalQuestion, load_eval_dataset, plain
from app.evaluation.retrieval_metrics import mean_scores, retrieval_scores
from app.generation.llm_provider import LLMProvider
from app.generation.prompts import JUDGE_PROMPT
from app.persistence.orm import EvaluationRunRow
from app.persistence.repositories import DocumentRepository, EvaluationRepository
from app.services.chat_service import ChatOptions, ChatService
from app.services.retrieval_service import RetrievalService

logger = get_logger(__name__)

## Retrieval configurations that can be compared: name -> search strategy and reranker flag.
RETRIEVAL_CONFIGS: dict[str, dict] = {
    "v1_semantic": {"strategy": "semantic", "use_reranker": False},
    "bm25_keyword": {"strategy": "keyword", "use_reranker": False},
    "hybrid_rrf": {"strategy": "hybrid", "use_reranker": False},
    "hybrid_rrf_rerank": {"strategy": "hybrid", "use_reranker": True},
    "graph_hybrid": {"strategy": "graph", "use_reranker": False},
    "graph_hybrid_rerank": {"strategy": "graph", "use_reranker": True},
}
## Answer pipelines that can be compared: name -> chat options.
ANSWER_CONFIGS: dict[str, ChatOptions] = {
    "v1_basic_rag": ChatOptions(mode="v1"),
    "v2_advanced_rag": ChatOptions(mode="v2"),
}
## Retrieval metrics broken down by category and domain (``{k}`` is filled in at run time).
BREAKDOWN_RETRIEVAL_METRICS = ("recall@{k}", "mrr", "hit_rate@{k}", "evidence_recall@{k}")
## Answer metrics broken down by category and domain.
BREAKDOWN_ANSWER_METRICS = (
    "answer_relevance",
    "keyword_recall",
    "faithfulness",
    "citation_correctness",
    "answer_completeness",
    "evidence_coverage",
    "correct",
)


class EvaluationRunner:
    """!
    @brief Runs the evaluation dataset through retrieval configurations and answer pipelines and saves a report.
    """

    def __init__(
        self,
        settings: Settings,
        retrieval: RetrievalService,
        chat: ChatService,
        documents: DocumentRepository,
        embeddings: EmbeddingService,
        results: EvaluationRepository,
        llm: LLMProvider | None = None,
    ) -> None:
        """!
        @brief Create the runner.
        @param settings Application settings (dataset path, results folder, chunking).
        @param retrieval Retrieval service used for the retrieval comparison.
        @param chat Chat service used for the answer comparison.
        @param documents Document repository (the indexed chunks).
        @param embeddings Embedding service used for answer relevance.
        @param results Repository where run summaries are stored.
        @param llm Optional LLM used as a judge.
        """
        self.settings = settings
        self.retrieval = retrieval
        self.chat = chat
        self.documents = documents
        self.embeddings = embeddings
        self.results = results
        self.llm = llm

    # ---------------------------------------------------------------- run
    def run(
        self,
        k: int = 5,
        retrieval_configs: list[str] | None = None,
        include_answers: bool = True,
        answer_configs: list[str] | None = None,
        llm_judge: bool = False,
        limit: int | None = None,
        dataset_path: Path | None = None,
        categories: list[str] | None = None,
    ) -> dict:
        """!
        @brief Run the evaluation and save the report (JSON, Markdown and a database row).
        @param k Cut-off rank for retrieval metrics and number of passages for answers.
        @param retrieval_configs Retrieval configurations to compare; None means all.
        @param include_answers Whether to evaluate the answer pipelines too.
        @param answer_configs Answer pipelines to compare; None means all.
        @param llm_judge Also score answers with the LLM judge (only if an LLM is configured).
        @param limit Only evaluate the first ``limit`` questions.
        @param dataset_path Dataset to use instead of the configured one.
        @param categories Only evaluate questions in these categories.
        @return The full report.
        @throws ValidationError If a configuration name is unknown or the knowledge base is empty.
        """
        started = time.perf_counter()
        path = dataset_path or self.settings.resolve(self.settings.evaluation_dataset_path)
        dataset = load_eval_dataset(path, PROJECT_ROOT)
        questions = [q for q in dataset.questions if not categories or q.category in categories]
        if limit:
            questions = questions[:limit]
        unknown = sorted(set(retrieval_configs or []) - set(RETRIEVAL_CONFIGS)) + sorted(
            set(answer_configs or []) - set(ANSWER_CONFIGS)
        )
        if unknown:
            raise ValidationError(f"Unknown evaluation configuration(s): {', '.join(unknown)}.")
        chunks = self.documents.all_chunks()
        if not chunks:
            raise ValidationError("The knowledge base is empty. Ingest the sample documents before evaluating.")
        corpus_names = {c.document_name for c in chunks}
        missing = sorted(d for d in dataset.documents if dataset.file_name(d) not in corpus_names)
        labels = {q.id: self._labels(q, dataset, chunks) for q in questions}

        report: dict = {
            "run_id": uuid.uuid4().hex[:12],
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "k": k,
            "dataset": {
                "path": self.settings.evaluation_dataset_path.as_posix(),  # same in reports from any OS
                "questions": len(questions),
                "answerable": sum(q.answerable for q in questions),
                "document_questions": sum(bool(q.evidence) for q in questions),
                "analytics_questions": sum(q.is_analytics for q in questions),
                "categories": _count(q.category for q in questions),
                "domains": _count(q.domain for q in questions),
            },
            "corpus": {
                "documents": len({c.document_id for c in chunks}),
                "chunks": len(chunks),
                "missing_manifest_documents": missing,
            },
            "system": {
                "embedding_model": self.embeddings.model_name,
                "reranker": "available" if self.retrieval.reranker_available else "unavailable",
                "generator": self.chat.generator.generator_label,
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "llm_judge": bool(llm_judge and self.llm is not None),
            },
            "retrieval": {},
            "answers": {},
        }
        for name in retrieval_configs or list(RETRIEVAL_CONFIGS):
            report["retrieval"][name] = self._eval_retrieval(name, questions, labels, k)
        if include_answers:
            for name in answer_configs or list(ANSWER_CONFIGS):
                report["answers"][name] = self._eval_answers(name, questions, dataset, labels, k, llm_judge)
        report["duration_seconds"] = round(time.perf_counter() - started, 2)
        self._save(report)
        return report

    # ------------------------------------------------------------- labels
    @staticmethod
    def _labels(q: EvalQuestion, dataset: EvalDataset, chunks: list[Chunk]) -> dict:
        """!
        @brief Resolve a question's relevance labels to the current document and chunk ids.
        @details A chunk is relevant when it belongs to a relevant document and contains one of the evidence
        excerpts (compared with plain()).
        @param q The question.
        @param dataset The dataset (for the manifest file names).
        @param chunks All indexed chunks.
        @return ``chunks`` (relevant chunk ids), ``evidence_chunks`` (matching chunk ids per excerpt),
                ``documents`` (relevant document ids) and ``document_names``.
        """
        names = {doc_id: dataset.file_name(doc_id) for doc_id in q.relevant_document_ids if doc_id in dataset.documents}
        by_name = defaultdict(list)
        for chunk in chunks:
            if chunk.document_name in names.values():
                by_name[chunk.document_name].append((chunk, plain(chunk.text)))
        evidence_chunks: list[set[str]] = []
        for item in q.evidence:
            excerpt = plain(item.text)
            name = names.get(item.doc_id)
            evidence_chunks.append({c.chunk_id for c, text in by_name.get(name, []) if excerpt in text})
        return {
            "chunks": set().union(*evidence_chunks) if evidence_chunks else set(),
            "evidence_chunks": evidence_chunks,
            "documents": {c.document_id for rows in by_name.values() for c, _ in rows},
            "document_names": set(names.values()),
        }

    # ---------------------------------------------------------- retrieval
    def _eval_retrieval(self, name: str, questions: list[EvalQuestion], labels: dict, k: int) -> dict:
        """!
        @brief Score one retrieval configuration on the answerable questions that have matched evidence.
        @details Adds document-level hit rate / recall and evidence recall (share of excerpts found in the top k)
        to the standard metrics.
        @param name Retrieval configuration name.
        @param questions Questions to evaluate.
        @param labels Relevance labels by question id.
        @param k Cut-off rank.
        @return Mean metrics, latency, breakdowns by category and domain, and per-question rows.
        """
        config = RETRIEVAL_CONFIGS[name]
        rows, per_question, latencies = [], [], []
        for q in questions:
            lab = labels[q.id]
            if not q.answerable or not lab["chunks"]:
                continue
            t0 = time.perf_counter()
            outcome = self.retrieval.search(
                q.question, config["strategy"], top_k=k, use_reranker=config["use_reranker"]
            )
            latencies.append((time.perf_counter() - t0) * 1000)
            ids = [r.chunk_id for r in outcome.results]
            scores = retrieval_scores(ids, lab["chunks"], k)
            retrieved_names = {r.chunk.document_name for r in outcome.results[:k]}
            found_names = retrieved_names & lab["document_names"]
            scores["doc_hit_rate"] = 1.0 if found_names else 0.0
            scores[f"doc_recall@{k}"] = len(found_names) / len(lab["document_names"])
            top = set(ids[:k])
            covered = [bool(chunk_ids & top) for chunk_ids in lab["evidence_chunks"]]
            scores[f"evidence_recall@{k}"] = sum(covered) / len(covered) if covered else 0.0
            rows.append(scores)
            per_question.append(
                {
                    "id": q.id,
                    "category": q.category,
                    "domain": q.domain,
                    "question": q.question,
                    **{m: round(v, 3) for m, v in scores.items()},
                    "relevant_chunks": len(lab["chunks"]),
                    "relevant_documents": sorted(lab["document_names"]),
                    "retrieved_documents": [r.chunk.document_name for r in outcome.results],
                }
            )
        keys = [m.format(k=k) for m in BREAKDOWN_RETRIEVAL_METRICS]
        return {
            "config": config,
            "metrics": mean_scores(rows),
            "questions_evaluated": len(rows),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "by_category": _breakdown(per_question, "category", keys),
            "by_domain": _breakdown(per_question, "domain", keys),
            "per_question": per_question,
        }

    # ------------------------------------------------------------ answers
    def _eval_answers(
        self, name: str, questions: list[EvalQuestion], dataset: EvalDataset, labels: dict, k: int, llm_judge: bool
    ) -> dict:
        """!
        @brief Score one answer pipeline on all questions.
        @details Unanswerable questions are correct when declined, analytics questions when the computed value
        matches, document questions by keyword recall (0 if refused). Refusal and analytics accuracy are added
        to the summary.
        @param name Answer pipeline name.
        @param questions Questions to evaluate.
        @param dataset The dataset (for analytics expectations).
        @param labels Relevance labels by question id.
        @param k Number of passages used for each answer.
        @param llm_judge Whether to add LLM judge scores.
        @return Mean metrics, latency, breakdowns by category and domain, and per-question rows.
        """
        options = ANSWER_CONFIGS[name].model_copy(update={"top_k": k})
        per_question, document_rows = [], []
        latencies = []
        for q in questions:
            t0 = time.perf_counter()
            response = self.chat.ask(q.question, session_id=f"eval-{name}", options=options, persist=False)
            latencies.append((time.perf_counter() - t0) * 1000)
            refused = bool(response["insufficient_evidence"])
            route = (response.get("route") or {}).get("route")
            row: dict = {
                "id": q.id,
                "category": q.category,
                "domain": q.domain,
                "question": q.question,
                "answerable": q.answerable,
                "refused": refused,
                "route": route,
                "answer": response["answer"][:600],
            }
            if not q.answerable:
                row["correct"] = 1.0 if refused else 0.0
            elif q.is_analytics:
                row.update(self._score_analytics(q, dataset, response))
                if q.expected_route:
                    row["route_correct"] = 1.0 if route == q.expected_route else 0.0
            else:
                metrics = self._score_document_answer(q, labels[q.id], response, refused)
                if llm_judge and self.llm is not None and not refused:
                    metrics.update(self._judge(q.question, response))
                document_rows.append(metrics)
                row.update({m: None if v is None else round(v, 3) for m, v in metrics.items()})
                row["correct"] = 0.0 if refused else round(metrics["keyword_recall"], 3)
            per_question.append(row)

        summary = mean_scores(document_rows)
        unanswerable = [r for r in per_question if not r["answerable"]]
        answerable = [r for r in per_question if r["answerable"]]
        analytics_rows = [r for r in per_question if "analytics_correct" in r]
        summary["unanswerable_declined"] = _rate(r["refused"] for r in unanswerable)
        summary["answerable_false_refusals"] = _rate(r["refused"] for r in answerable)
        summary["refusal_accuracy"] = _rate(
            r["refused"] if not r["answerable"] else not r["refused"] for r in per_question
        )
        summary["analytics_accuracy"] = _rate(r["analytics_correct"] for r in analytics_rows)
        summary["analytics_route_accuracy"] = _rate(r["route_correct"] for r in analytics_rows if "route_correct" in r)
        return {
            "options": options.model_dump(),
            "metrics": summary,
            "questions_evaluated": len(questions),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "by_category": _breakdown(per_question, "category", BREAKDOWN_ANSWER_METRICS),
            "by_domain": _breakdown(per_question, "domain", BREAKDOWN_ANSWER_METRICS),
            "per_question": per_question,
        }

    def _score_document_answer(self, q: EvalQuestion, lab: dict, response: dict, refused: bool) -> dict:
        """!
        @brief Answer-quality metrics for a document question.
        @param q The question.
        @param lab The question's relevance labels.
        @param response The chat response dict.
        @param refused Whether the system declined to answer.
        @return Answer relevance, keyword recall, faithfulness, completeness, evidence coverage, context relevance
                and citation correctness.
        """
        cited_docs = [c["document_id"] for c in response["citations"]]
        ctx = response["contexts"]
        quality = response.get("quality") or {}
        metrics = {
            "answer_relevance": semantic_similarity(
                response["answer"], q.expected_answer, self.embeddings.embed_documents
            )
            if not refused
            else 0.0,
            "keyword_recall": keyword_recall(response["answer"], q.answer_keywords) if not refused else 0.0,
            # Only genuinely computed scores are averaged; refusals score 0 as before.
            "faithfulness": (response["validation"] or {}).get("faithfulness") if not refused else 0.0,
            "answer_completeness": quality.get("completeness", {}).get("value"),
            "evidence_coverage": quality.get("evidence_coverage", {}).get("value"),
            **context_relevance(
                [c["chunk_id"] for c in ctx], lab["chunks"], [c["document_id"] for c in ctx], lab["documents"]
            ),
        }
        cc = citation_correctness(cited_docs, lab["documents"])
        metrics["citation_correctness"] = cc if cc is not None else 0.0
        return metrics

    @staticmethod
    def _score_analytics(q: EvalQuestion, dataset: EvalDataset, response: dict) -> dict:
        """!
        @brief Check an analytics answer against the expected value (within tolerance) and expected label.
        @param q The question.
        @param dataset The dataset (analytics expectations and tolerance).
        @param response The chat response dict.
        @return ``analytics_correct``, ``correct`` and the expected and computed values.
        """
        spec = dataset.analytics.get(q.analytics_id or "", {})
        expected, label = spec.get("expected_value"), spec.get("expected_label")
        results = response.get("analytics") or []
        value = results[0].get("value") if results else None
        correct = (
            expected is not None
            and value is not None
            and math.isclose(float(value), float(expected), abs_tol=dataset.analytics_tolerance)
            and (label is None or str(label).lower() in response["answer"].lower())
        )
        return {
            "analytics_correct": 1.0 if correct else 0.0,
            "correct": 1.0 if correct else 0.0,
            "expected_value": expected,
            "expected_label": label,
            "computed_value": value,
        }

    def _judge(self, question: str, response: dict) -> dict:
        """!
        @brief Ask the LLM judge to score relevance and faithfulness (1-5, scaled to 0..1).
        @param question The question.
        @param response The chat response dict (answer and up to 5 contexts are sent).
        @return ``judge_relevance`` and ``judge_faithfulness``, or an empty dict if the judge fails.
        """
        context = "\n".join(f"[{c['marker']}] {c['text'][:600]}" for c in response["contexts"][:5])
        try:
            data = self.llm.generate_json(
                [
                    {
                        "role": "user",
                        "content": JUDGE_PROMPT.format(question=question, context=context, answer=response["answer"]),
                    }
                ],
                temperature=0.0,
                max_tokens=150,
            )
            return {
                "judge_relevance": float(data.get("relevance", 0)) / 5,
                "judge_faithfulness": float(data.get("faithfulness", 0)) / 5,
            }
        except Exception as exc:
            logger.warning("LLM judge failed", extra={"data": {"error": str(exc)}})
            return {}

    # --------------------------------------------------------------- save
    def _save(self, report: dict) -> None:
        """!
        @brief Save the report: ``eval_<run_id>.json``, ``latest.json``, ``latest_report.md`` and a database row.
        @param report The full report.
        """
        out_dir = self.settings.evaluation_results_path
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"eval_{report['run_id']}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "latest_report.md").write_text(render_markdown_report(report), encoding="utf-8")
        self.results.save(
            EvaluationRunRow(
                run_id=report["run_id"],
                duration_seconds=report["duration_seconds"],
                config={"k": report["k"], "system": report["system"]},
                results=report,
            )
        )


def _count(values) -> dict[str, int]:
    """!
    @brief Count occurrences of each value.
    @param values Iterable of hashable values.
    @return Counts sorted by value.
    """
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    return dict(sorted(counts.items()))


def _rate(values) -> float | None:
    """!
    @brief Share of truthy values.
    @param values Iterable of values.
    @return The rate rounded to 4 decimals, or None when there are no values.
    """
    items = [float(bool(v)) for v in values]
    return round(sum(items) / len(items), 4) if items else None


def _breakdown(rows: list[dict], key: str, metrics) -> dict[str, dict]:
    """!
    @brief Mean of the given metrics per group (category or domain).
    @param rows Per-question rows.
    @param key Row field to group by.
    @param metrics Metric names to average (missing and None values are skipped).
    @return Per group: question count and metric means.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    out = {}
    for group, items in sorted(groups.items()):
        summary: dict = {"questions": len(items)}
        for metric in metrics:
            values = [r[metric] for r in items if metric in r and r[metric] is not None]
            if values:
                summary[metric] = round(sum(values) / len(values), 4)
        out[group] = summary
    return out


def _fmt(value) -> str:
    """!
    @brief Format a metric for the Markdown report.
    @param value The metric value or None.
    @return Three decimals, or ``"n/a"``.
    """
    return "n/a" if value is None else f"{value:.3f}"


def render_markdown_report(report: dict) -> str:
    """!
    @brief Render the evaluation report as Markdown tables (retrieval, answer quality and per-category breakdowns).
    @param report The full report from EvaluationRunner.run().
    @return The Markdown text.
    """
    k = report["k"]
    ds = report["dataset"]
    lines = [
        f"# Evaluation report `{report['run_id']}`",
        "",
        f"- Created: {report['created_at']} (duration {report['duration_seconds']} s)",
        f"- Dataset: {ds['questions']} questions ({ds['answerable']} answerable; {ds['document_questions']} with "
        f"document evidence; {ds['analytics_questions']} structured-data questions)",
        f"- Corpus: {report['corpus']['documents']} documents, {report['corpus']['chunks']} chunks",
        f"- Embedding model: `{report['system']['embedding_model']}`; reranker: {report['system']['reranker']}; "
        f"generator: `{report['system']['generator']}`; LLM judge: {'on' if report['system']['llm_judge'] else 'off'}",
        f"- Chunking: {report['system']['chunk_size']} chars, overlap {report['system']['chunk_overlap']}",
        "",
        f"## Retrieval (k={k}, questions with document evidence)",
        "",
        f"| Configuration | Precision@{k} | Recall@{k} | Hit@{k} | MRR | Evidence recall@{k} | Doc recall@{k} | "
        "Avg latency (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, data in report["retrieval"].items():
        m = data["metrics"]
        if not m:
            continue
        lines.append(
            f"| {name} | {m[f'precision@{k}']:.3f} | {m[f'recall@{k}']:.3f} | {m[f'hit_rate@{k}']:.3f} | "
            f"{m['mrr']:.3f} | {m[f'evidence_recall@{k}']:.3f} | {m[f'doc_recall@{k}']:.3f} | {data['avg_latency_ms']} |"
        )
    if report["retrieval"]:
        lines += ["", f"### Recall@{k} by question category", ""]
        names = list(report["retrieval"])
        categories = sorted({c for d in report["retrieval"].values() for c in d["by_category"]})
        lines += ["| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for category in categories:
            cells = [_fmt(report["retrieval"][n]["by_category"].get(category, {}).get(f"recall@{k}")) for n in names]
            count = next(
                d["by_category"][category]["questions"]
                for d in report["retrieval"].values()
                if category in d["by_category"]
            )
            lines.append(f"| {category} ({count}) | " + " | ".join(cells) + " |")
    if report["answers"]:
        lines += [
            "",
            "## Answer quality",
            "",
            "Document-question metrics are averaged over answerable questions with document evidence.",
            "",
            "Faithfulness is averaged over answers where it was calculated; completeness and evidence coverage "
            "over multi-part and comparison questions (see `docs/evaluation.md`).",
            "",
            "| Pipeline | Answer relevance | Keyword recall | Faithfulness | Completeness | Evidence coverage | "
            "Citation correctness | Context relevance (chunk) | Unanswerable declined | False refusals | "
            "Analytics accuracy | Avg latency (ms) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, data in report["answers"].items():
            m = data["metrics"]
            lines.append(
                f"| {name} | {_fmt(m.get('answer_relevance'))} | {_fmt(m.get('keyword_recall'))} | "
                f"{_fmt(m.get('faithfulness'))} | {_fmt(m.get('answer_completeness'))} | "
                f"{_fmt(m.get('evidence_coverage'))} | {_fmt(m.get('citation_correctness'))} | "
                f"{_fmt(m.get('context_relevance_chunk'))} | {_fmt(m['unanswerable_declined'])} | "
                f"{_fmt(m['answerable_false_refusals'])} | {_fmt(m['analytics_accuracy'])} | {data['avg_latency_ms']} |"
            )
        lines += [
            "",
            "### Answer correctness by category",
            "",
            "`correct` = keyword recall for document questions (0 if refused), exact match for analytics "
            "questions, declined for unanswerable questions.",
            "",
        ]
        names = list(report["answers"])
        categories = sorted({c for d in report["answers"].values() for c in d["by_category"]})
        lines += ["| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for category in categories:
            cells = [_fmt(report["answers"][n]["by_category"].get(category, {}).get("correct")) for n in names]
            lines.append(f"| {category} | " + " | ".join(cells) + " |")
        lines += ["", "### Answer completeness by category (multi-part and comparison questions)", ""]
        lines += ["| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for category in categories:
            cells = [
                _fmt(report["answers"][n]["by_category"].get(category, {}).get("answer_completeness")) for n in names
            ]
            if any(c != "n/a" for c in cells):
                lines.append(f"| {category} | " + " | ".join(cells) + " |")
    lines += ["", "Metrics are produced by `scripts/evaluate_rag.py`; see `docs/evaluation.md` for definitions.", ""]
    return "\n".join(lines)
