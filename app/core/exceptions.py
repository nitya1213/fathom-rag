"""!
@file exceptions.py
@brief Domain exceptions.
@details
Each exception carries an HTTP status code so the API layer can translate it into
a safe, user-facing error without leaking stack traces.
@author nitya
"""

from __future__ import annotations


class AppError(Exception):
    """!
    @brief Base class of all domain errors; carries an HTTP status code and a machine-readable error code.
    @par Fields
    - status_code: HTTP status returned by the API error handler.
    - error_code: Stable identifier put in the "error" field of the JSON response.
    """

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        """!
        @brief Create the error.
        @param message Human-readable message, safe to show to the user.
        @param details Optional extra context returned in the "details" field.
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(AppError):
    """! @brief Invalid input (422)."""

    status_code = 422
    error_code = "validation_error"


class UnsupportedFileTypeError(ValidationError):
    """! @brief Uploaded file has an extension that is not allowed (415)."""

    status_code = 415
    error_code = "unsupported_file_type"


class FileTooLargeError(ValidationError):
    """! @brief Uploaded file exceeds the configured size limit (413)."""

    status_code = 413
    error_code = "file_too_large"


class EmptyDocumentError(ValidationError):
    """! @brief Document contains no extractable text (422)."""

    error_code = "empty_document"


class DocumentParsingError(ValidationError):
    """! @brief Document could not be parsed (422)."""

    error_code = "document_parsing_error"


class NotFoundError(AppError):
    """! @brief Requested resource does not exist (404)."""

    status_code = 404
    error_code = "not_found"


class EmbeddingError(AppError):
    """! @brief Embedding model failed or is unavailable (503)."""

    status_code = 503
    error_code = "embedding_error"


class VectorStoreError(AppError):
    """! @brief Vector store (Qdrant) failed or is unavailable (503)."""

    status_code = 503
    error_code = "vector_store_error"


class LLMProviderError(AppError):
    """! @brief The LLM provider returned an error or an unusable response (502)."""

    status_code = 502
    error_code = "llm_provider_error"


class LLMNotConfiguredError(LLMProviderError):
    """! @brief An LLM is required but no provider is configured (503)."""

    status_code = 503
    error_code = "llm_not_configured"


class AnalyticsError(ValidationError):
    """! @brief Analytics query could not be parsed or executed (422)."""

    error_code = "analytics_error"
