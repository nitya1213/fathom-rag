"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.dependencies import AppContainer
from app.api.routes import analytics, chat, documents, evaluation, health, retrieval
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(settings: Settings | None = None, container: AppContainer | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = container is None
        app.state.container = container or AppContainer(settings)
        if owned and settings.warmup_models:
            app.state.container.warmup()
        if owned and settings.auto_ingest_samples:
            app.state.container.ingest_samples_if_empty()
        logger.info("Application started", extra={"data": {"env": settings.app_env}})
        yield
        if owned:
            app.state.container.close()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Hybrid RAG, reranking, GraphRAG, controlled agents and structured analytics with citations.",
        lifespan=lifespan,
    )
    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["*"], allow_headers=["*"]
        )

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        logger.warning("Request failed", extra={"data": {"error": exc.error_code, "message": exc.message}})
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "message": exc.message, "details": exc.details},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "message": "Invalid request.", "details": {"errors": errors}},
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "message": "An unexpected error occurred.", "details": {}},
        )

    for module in (health, documents, chat, retrieval, analytics, evaluation):
        app.include_router(module.router)
    return app


app = create_app()  # `uvicorn app.main:app`; components are built lazily in the lifespan hook
