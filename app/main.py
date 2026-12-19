"""!
@file main.py
@brief FastAPI application factory.
@details
Builds the FastAPI app: logging, CORS, error handlers and routers. Heavy components (models,
vector store, database) live in an AppContainer that is created lazily in the lifespan hook, so
importing this module stays cheap.
@author nitya
"""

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
    """!
    @brief Create and configure the FastAPI application.
    @details If a container is passed (tests), the app uses it as is and never warms up, ingests or
    closes it; otherwise the lifespan hook builds its own container and owns its lifecycle.
    @param settings Settings to use; defaults to the container's settings, then to get_settings().
    @param container Pre-built dependency container; None means build one at startup.
    @return The configured FastAPI app with all routers and exception handlers registered.
    """
    settings = settings or (container.settings if container else get_settings())
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """!
        @brief Startup/shutdown hook: build the container, optionally warm up and seed it, close it on exit.
        @param app The FastAPI app; the container is stored on app.state.container.
        @return Async iterator that yields once while the app is serving.
        """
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
        """!
        @brief Turn a domain error into a JSON response with its own status code.
        @param _ The request (unused).
        @param exc The raised AppError.
        @return JSON body {error, message, details} with exc.status_code.
        """
        logger.warning("Request failed", extra={"data": {"error": exc.error_code, "message": exc.message}})
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "message": exc.message, "details": exc.details},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        """!
        @brief Flatten FastAPI request validation errors into the common error format.
        @param _ The request (unused).
        @param exc The validation error raised by FastAPI.
        @return 422 JSON response listing each invalid field and its message.
        """
        errors = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "message": "Invalid request.", "details": {"errors": errors}},
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception) -> JSONResponse:
        """!
        @brief Last-resort handler: log the stack trace, return a generic 500 without leaking details.
        @param _ The request (unused).
        @param exc The unexpected exception.
        @return 500 JSON response with a generic message.
        """
        logger.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "message": "An unexpected error occurred.", "details": {}},
        )

    for module in (health, documents, chat, retrieval, analytics, evaluation):
        app.include_router(module.router)
    return app


app = create_app()  # `uvicorn app.main:app`; components are built lazily in the lifespan hook
