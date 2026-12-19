"""!
@file api_client.py
@brief Thin HTTP client for the FastAPI backend.
@details
The UI never computes or invents values itself: every number, answer and list shown in Streamlit
comes from one of these calls. Errors (network failures and HTTP status >= 400) are turned into
ApiError so the pages can show a single readable message.
@author nitya
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

## Backend base URL, taken from the API_BASE_URL environment variable (default: local backend on port 8000).
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    """!
    @brief Error raised for any failed backend call, carrying a message the UI can show directly.
    """

    def __init__(self, message: str, status_code: int | None = None, code: str | None = None) -> None:
        """!
        @brief Store the message together with the HTTP status and the backend error code.
        @param message Human-readable error message.
        @param status_code HTTP status code, or None when the backend could not be reached.
        @param code Machine-readable error code from the backend's error body, if any.
        """
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class ApiClient:
    """!
    @brief Wraps every backend endpoint the UI uses in one method each.
    """

    def __init__(self, base_url: str = DEFAULT_API_URL, timeout: float = 300.0) -> None:
        """!
        @brief Create a reusable httpx client for the backend.
        @param base_url Backend base URL; a trailing slash is removed.
        @param timeout Request timeout in seconds (long, because local LLM answers can be slow).
        """
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    # ------------------------------------------------------------ plumbing
    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """!
        @brief Send one request and decode the JSON response.
        @param method HTTP method (GET, POST, DELETE).
        @param path Endpoint path relative to the base URL.
        @param kwargs Extra arguments passed to httpx (params, json, files, data).
        @return The decoded JSON body, or None for 204 / empty responses.
        @throws ApiError If the backend is unreachable or answers with status >= 400.
        """
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"Cannot reach the API at {self.base_url} ({exc.__class__.__name__}).") from exc
        if response.status_code >= 400:
            raise _error_from(response)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # -------------------------------------------------------------- health
    def health(self) -> dict:
        """!
        @brief Fetch backend health and component status.
        @return The /health response (status, version, components).
        """
        return self._request("GET", "/health")

    # ----------------------------------------------------------- documents
    def list_documents(self) -> list[dict]:
        """!
        @brief List all documents known to the backend.
        @return One dict per document.
        """
        return self._request("GET", "/documents")

    def get_document(self, document_id: str, include_chunks: bool = False) -> dict:
        """!
        @brief Fetch one document's details.
        @param document_id Id of the document.
        @param include_chunks Also return the document's chunks.
        @return The document details.
        """
        return self._request("GET", f"/documents/{document_id}", params={"include_chunks": include_chunks})

    def upload(
        self,
        files: list[tuple[str, bytes, str]],
        category: str | None = None,
        tags: str | None = None,
        force: bool = False,
    ) -> dict:
        """!
        @brief Upload and index one or more files.
        @param files (file name, content bytes, MIME type) per file; an empty MIME type falls back to
               application/octet-stream.
        @param category Optional category stored with every uploaded document.
        @param tags Optional comma-separated tags.
        @param force Re-index files even if the same content was already ingested.
        @return Per-file results and errors from the backend.
        """
        data = {"force": str(force).lower()}
        if category:
            data["category"] = category
        if tags:
            data["tags"] = tags
        multipart = [("files", (name, content, mime or "application/octet-stream")) for name, content, mime in files]
        return self._request("POST", "/documents/upload", files=multipart, data=data)

    def delete_document(self, document_id: str) -> None:
        """!
        @brief Delete a document and its chunks from the knowledge base.
        @param document_id Id of the document to delete.
        """
        self._request("DELETE", f"/documents/{document_id}")

    def reindex(self, document_ids: list[str] | None, recreate: bool, rechunk: bool) -> dict:
        """!
        @brief Re-embed documents into the vector store.
        @param document_ids Documents to reindex; None or an empty list means all documents.
        @param recreate Drop and recreate the vector collection first.
        @param rechunk Re-split the source text into chunks before embedding.
        @return The backend's reindex summary.
        """
        payload = {"document_ids": document_ids or None, "recreate_collection": recreate, "rechunk": rechunk}
        return self._request("POST", "/documents/reindex", json=payload)

    # ---------------------------------------------------------------- chat
    def chat(self, payload: dict) -> dict:
        """!
        @brief Ask a question and wait for the full answer.
        @param payload Chat request body (question, session id, options).
        @return The chat response.
        """
        return self._request("POST", "/chat", json=payload)

    def stream_chat(self, payload: dict) -> Iterator[dict]:
        """!
        @brief Ask a question and stream the answer as NDJSON events.
        @details Events are ``start`` (retrieval metadata), ``token`` and ``end`` (full response).
        @param payload Chat request body (question, session id, options).
        @return Iterator over the decoded events, in arrival order.
        @throws ApiError If the request fails or the backend answers with status >= 400.
        """
        try:
            with self._client.stream("POST", "/chat/stream", json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    raise _error_from(response)
                for line in response.iter_lines():
                    if line.strip():
                        yield json.loads(line)
        except httpx.HTTPError as exc:
            raise ApiError(f"Streaming request failed ({exc.__class__.__name__}).") from exc

    def history(self, session_id: str) -> list[dict]:
        """!
        @brief Load the stored conversation of a session.
        @param session_id Conversation id.
        @return The stored messages.
        """
        return self._request("GET", "/chat/history", params={"session_id": session_id})["messages"]

    def clear_history(self, session_id: str) -> int:
        """!
        @brief Delete the stored conversation of a session.
        @param session_id Conversation id.
        @return Number of deleted messages.
        """
        return self._request("DELETE", "/chat/history", params={"session_id": session_id})["deleted"]

    # ----------------------------------------------------------- retrieval
    def search(self, payload: dict) -> dict:
        """!
        @brief Run retrieval only (no generation) and return scored chunks.
        @param payload Search request body (query, strategy, top_k, candidate_k, reranking, document filter).
        @return The search response with per-stage scores.
        """
        return self._request("POST", "/retrieval/search", json=payload)

    def graph_search(self, payload: dict) -> dict:
        """!
        @brief Search the knowledge graph.
        @param payload Graph search request body.
        @return Matched entities, relations and supporting chunks.
        """
        return self._request("POST", "/retrieval/graph-search", json=payload)

    def graph_entities(self, limit: int = 25) -> dict:
        """!
        @brief List the most connected knowledge-graph entities.
        @param limit Maximum number of entities.
        @return The entity listing.
        """
        return self._request("GET", "/retrieval/graph/entities", params={"limit": limit})

    # ----------------------------------------------------------- analytics
    def analytics_query(self, question: str | None = None, query: dict | None = None) -> dict:
        """!
        @brief Run an analytics query, either from natural language or as a structured query.
        @param question Natural-language question (parsed by the backend).
        @param query Structured query dict (operation, metric, filters, ...).
        @return The analytics result (summary, calculation, table, chart).
        """
        return self._request("POST", "/analytics/query", json={"question": question, "query": query})

    def dataset(self, rows: int = 20) -> dict:
        """!
        @brief Fetch the structured dataset's schema, a preview and example questions.
        @param rows Number of preview rows.
        @return Dataset info, preview rows and examples.
        """
        return self._request("GET", "/analytics/dataset", params={"rows": rows})

    def analytics_examples(self, limit: int = 6) -> list[str]:
        """!
        @brief Fetch example analytics questions generated from the dataset schema.
        @param limit Maximum number of examples.
        @return The example questions.
        """
        return self._request("GET", "/analytics/examples", params={"limit": limit})["examples"]

    # ---------------------------------------------------------- evaluation
    def evaluation_questions(self, category: str | None = None, limit: int = 80) -> list[dict]:
        """!
        @brief List questions from the evaluation dataset.
        @param category Only return questions of this category; None returns all.
        @param limit Maximum number of questions.
        @return The evaluation questions.
        """
        params: dict[str, Any] = {"limit": limit}
        if category:
            params["category"] = category
        return self._request("GET", "/evaluation/questions", params=params)["questions"]

    def run_evaluation(self, payload: dict) -> dict:
        """!
        @brief Run an evaluation over a set of questions.
        @param payload Evaluation request body (question selection and options).
        @return The evaluation run with per-question results and aggregate metrics.
        """
        return self._request("POST", "/evaluation/run", json=payload)

    def evaluation_results(self, limit: int = 10) -> list[dict]:
        """!
        @brief List previous evaluation runs.
        @param limit Maximum number of runs.
        @return The stored runs.
        """
        return self._request("GET", "/evaluation/results", params={"limit": limit})["runs"]


def _error_from(response: httpx.Response) -> ApiError:
    """!
    @brief Build an ApiError from a failed HTTP response.
    @details Uses the backend's JSON error body (message / detail / error code) when present,
    otherwise the status code and the first 300 characters of the raw body.
    @param response The failed response.
    @return The error to raise.
    """
    try:
        body = response.json()
        if isinstance(body, dict):
            message = body.get("message") or body.get("detail") or response.text
            return ApiError(str(message), response.status_code, body.get("error"))
    except ValueError:
        pass
    return ApiError(f"HTTP {response.status_code}: {response.text[:300]}", response.status_code)
