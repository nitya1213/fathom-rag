from fastapi import APIRouter, Depends, Query

from app.api.dependencies import AppContainer, get_container
from app.api.schemas import AnalyticsRequest, AnalyticsResponse
from app.core.exceptions import ValidationError

router = APIRouter(prefix="/analytics", tags=["analytics"])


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


@router.get("/dataset", summary="Dataset schema, size and a preview")
def dataset(rows: int = Query(20, ge=1, le=500), container: AppContainer = Depends(get_container)) -> dict:
    return {
        "info": container.analytics.dataset_info(),
        "preview": container.analytics.preview(rows),
        "examples": container.analytics.example_questions(),
    }


@router.get("/examples", summary="Example questions generated from the dataset schema")
def examples(limit: int = Query(6, ge=1, le=20), container: AppContainer = Depends(get_container)) -> dict:
    return {"examples": container.analytics.example_questions(limit)}
