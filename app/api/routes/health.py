from fastapi import APIRouter, Depends

from app import __version__
from app.api.dependencies import AppContainer, get_container
from app.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service and component health")
def health(container: AppContainer = Depends(get_container)) -> HealthResponse:
    components = container.health()
    status = "ok" if components["vector_store"].get("status") == "ok" else "degraded"
    return HealthResponse(status=status, version=__version__, components=components)
