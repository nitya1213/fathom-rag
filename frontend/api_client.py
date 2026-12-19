"""Thin HTTP client for the FastAPI backend. The UI never computes or invents values itself."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class ApiClient:
    def __init__(self, base_url: str = DEFAULT_API_URL, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    # ------------------------------------------------------------ plumbing
    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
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
        return self._request("GET", "/health")

    # ----------------------------------------------------------- documents
    def list_documents(self) -> list[dict]:
        return self._request("GET", "/documents")

    def get_document(self, document_id: str, include_chunks: bool = False) -> dict:
        return self._request("GET", f"/documents/{document_id}", params={"include_chunks": include_chunks})

    def upload(
        self,
        files: list[tuple[str, bytes, str]],
        category: str | None = None,
        tags: str | None = None,
        force: bool = False,
    ) -> dict:
        data = {"force": str(force).lower()}
        if category:
            data["category"] = category
        if tags:
            data["tags"] = tags
        multipart = [("files", (name, content, mime or "application/octet-stream")) for name, content, mime in files]
        return self._request("POST", "/documents/upload", files=multipart, data=data)

    def delete_document(self, document_id: str) -> None:
        self._request("DELETE", f"/documents/{document_id}")

    def reindex(self, document_ids: list[str] | None, recreate: bool, rechunk: bool) -> dict:
        payload = {"document_ids": document_ids or None, "recreate_collection": recreate, "rechunk": rechunk}
        return self._request("POST", "/documents/reindex", json=payload)

    # ---------------------------------------------------------------- chat
    def chat(self, payload: dict) -> dict:
        return self._request("POST", "/chat", json=payload)

    def stream_chat(self, payload: dict) -> Iterator[dict]:
        """Yield NDJSON events: ``start`` (retrieval metadata), ``token`` and ``end`` (full response)."""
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
        return self._request("GET", "/chat/history", params={"session_id": session_id})["messages"]

    def clear_history(self, session_id: str) -> int:
        return self._request("DELETE", "/chat/history", params={"session_id": session_id})["deleted"]

    # ----------------------------------------------------------- retrieval
    def search(self, payload: dict) -> dict:
        return self._request("POST", "/retrieval/search", json=payload)

    def graph_search(self, payload: dict) -> dict:
        return self._request("POST", "/retrieval/graph-search", json=payload)

    def graph_entities(self, limit: int = 25) -> dict:
        return self._request("GET", "/retrieval/graph/entities", params={"limit": limit})

    # ----------------------------------------------------------- analytics
    def analytics_query(self, question: str | None = None, query: dict | None = None) -> dict:
        return self._request("POST", "/analytics/query", json={"question": question, "query": query})

    def dataset(self, rows: int = 20) -> dict:
        return self._request("GET", "/analytics/dataset", params={"rows": rows})

    def analytics_examples(self, limit: int = 6) -> list[str]:
        return self._request("GET", "/analytics/examples", params={"limit": limit})["examples"]

    # ---------------------------------------------------------- evaluation
    def evaluation_questions(self, category: str | None = None, limit: int = 80) -> list[dict]:
        params: dict[str, Any] = {"limit": limit}
        if category:
            params["category"] = category
        return self._request("GET", "/evaluation/questions", params=params)["questions"]

    def run_evaluation(self, payload: dict) -> dict:
        return self._request("POST", "/evaluation/run", json=payload)

    def evaluation_results(self, limit: int = 10) -> list[dict]:
        return self._request("GET", "/evaluation/results", params={"limit": limit})["runs"]


def _error_from(response: httpx.Response) -> ApiError:
    try:
        body = response.json()
        if isinstance(body, dict):
            message = body.get("message") or body.get("detail") or response.text
            return ApiError(str(message), response.status_code, body.get("error"))
    except ValueError:
        pass
    return ApiError(f"HTTP {response.status_code}: {response.text[:300]}", response.status_code)
