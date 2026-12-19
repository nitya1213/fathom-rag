"""!
@file evaluation.py
@brief Evaluation routes: run the suite, browse the labelled questions, list past runs.
@author nitya
"""

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import AppContainer, get_container
from app.api.schemas import EvaluationRequest
from app.core.config import PROJECT_ROOT
from app.evaluation.dataset import load_eval_dataset

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


## @brief Run the evaluation suite on the labelled dataset (may take a minute).
#  @param request Evaluation options (k, configs, answer evaluation, LLM judge, limit, categories).
#  @param container Dependency container (injected).
#  @return The evaluation report.
@router.post("/run", summary="Run the evaluation suite on the labelled dataset (may take a minute)")
def run_evaluation(request: EvaluationRequest, container: AppContainer = Depends(get_container)) -> dict:
    return container.evaluation.run(
        k=request.k,
        retrieval_configs=request.retrieval_configs,
        include_answers=request.include_answers,
        answer_configs=request.answer_configs,
        llm_judge=request.llm_judge,
        limit=request.limit,
        categories=request.categories,
    )


## @brief Questions from the labelled evaluation dataset, for examples and browsing.
#  @param category Optional category filter.
#  @param domain Optional domain filter.
#  @param limit Maximum number of questions returned (the total counts all matches).
#  @param container Dependency container (injected).
#  @return Dict with total and the questions, each with its relevant document file names.
@router.get("/questions", summary="Questions from the labelled evaluation dataset (for examples and browsing)")
def evaluation_questions(
    category: str | None = Query(None, max_length=40),
    domain: str | None = Query(None, max_length=40),
    limit: int = Query(80, ge=1, le=500),
    container: AppContainer = Depends(get_container),
) -> dict:
    settings = container.settings
    dataset = load_eval_dataset(settings.resolve(settings.evaluation_dataset_path), PROJECT_ROOT)
    questions = [
        q
        for q in dataset.questions
        if (category is None or q.category == category) and (domain is None or q.domain == domain)
    ]
    return {
        "total": len(questions),
        "questions": [
            {
                "id": q.id,
                "question": q.question,
                "category": q.category,
                "domain": q.domain,
                "difficulty": q.difficulty,
                "answerable": q.answerable,
                "relevant_documents": [dataset.file_name(d) for d in q.relevant_document_ids if d in dataset.documents],
            }
            for q in questions[:limit]
        ],
    }


## @brief Previous evaluation runs, most recent first.
#  @param limit Maximum number of runs.
#  @param container Dependency container (injected).
#  @return Dict with a runs list (id, timestamp, duration, results).
@router.get("/results", summary="Previous evaluation runs (most recent first)")
def evaluation_results(limit: int = Query(5, ge=1, le=50), container: AppContainer = Depends(get_container)) -> dict:
    runs = container.evaluations.latest(limit)
    return {
        "runs": [
            {
                "run_id": r.run_id,
                "created_at": r.created_at.isoformat(),
                "duration_seconds": r.duration_seconds,
                "results": r.results,
            }
            for r in runs
        ]
    }
