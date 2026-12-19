"""Domain exceptions.

Each exception carries an HTTP status code so the API layer can translate it into
a safe, user-facing error without leaking stack traces.
"""

from __future__ import annotations


class AppError(Exception):
    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(AppError):
    status_code = 422
    error_code = "validation_error"


class UnsupportedFileTypeError(ValidationError):
    status_code = 415
    error_code = "unsupported_file_type"


class FileTooLargeError(ValidationError):
    status_code = 413
    error_code = "file_too_large"


class EmptyDocumentError(ValidationError):
    error_code = "empty_document"


class DocumentParsingError(ValidationError):
    error_code = "document_parsing_error"


class NotFoundError(AppError):
    status_code = 404
    error_code = "not_found"


class EmbeddingError(AppError):
    status_code = 503
    error_code = "embedding_error"


class VectorStoreError(AppError):
    status_code = 503
    error_code = "vector_store_error"


class LLMProviderError(AppError):
    status_code = 502
    error_code = "llm_provider_error"


class LLMNotConfiguredError(LLMProviderError):
    status_code = 503
    error_code = "llm_not_configured"


class AnalyticsError(ValidationError):
    error_code = "analytics_error"
