"""!
@file analytics.py
@brief Analytics routes: validated calculations over the structured dataset.
@author nitya
"""

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import AppContainer, get_container
from app.api.schemas import AnalyticsRequest, AnalyticsResponse
from app.core.exceptions import ValidationError

router = APIRouter(prefix="/analytics", tags=["analytics"])


## @brief Run a validated calculation from a structured query or a natural-language question.
#  @details The structured query wins when both are given.
#  @param request Question or structured AnalyticsQuery.
#  @param container Dependency container (injected).
#  @return The calculation result (summary, value, table, chart spec, ...).
#  @throws ValidationError If neither 'question' nor 'query' is provided.
@router.post(
    "/query",
    response_model=AnalyticsResponse,
    summary="Run a validated calculation (natural-language question or structured query)",
)
def analytics_query(request: AnalyticsRequest, container: AppContainer = Depends(get_container)) -> AnalyticsResponse:
    if request.query is not None:
        result = container.analytics.run(request.query)
    elif request.question:
        result = container.analytics.ask(request.question)
    else:
        raise ValidationError("Provide either 'question' or 'query'.")
    return AnalyticsResponse(**result.to_dict())


## @brief Dataset schema, size, a preview of the first rows and example questions.
#  @param rows Number of preview rows (1-500).
#  @param container Dependency container (injected).
#  @return Dict with info, preview and examples.
@router.get("/dataset", summary="Dataset schema, size and a preview")
def dataset(rows: int = Query(20, ge=1, le=500), container: AppContainer = Depends(get_container)) -> dict:
    return {
        "info": container.analytics.dataset_info(),
        "preview": container.analytics.preview(rows),
        "examples": container.analytics.example_questions(),
    }


## @brief Example questions generated from the dataset schema.
#  @param limit Maximum number of examples (1-20).
#  @param container Dependency container (injected).
#  @return Dict with an examples list.
@router.get("/examples", summary="Example questions generated from the dataset schema")
def examples(limit: int = Query(6, ge=1, le=20), container: AppContainer = Depends(get_container)) -> dict:
    return {"examples": container.analytics.example_questions(limit)}
