## @file smoke_test.py
#  @brief End-to-end smoke test against a running API.
#  @details The module docstring below is the --help text, so it stays a plain docstring.
#  @author nitya
"""End-to-end smoke test against a running API.

Exercises every feature area once (health, V1/V2 chat, refusal, streaming, analytics,
retrieval strategies, graph search, upload/delete, history) and exits non-zero on the first
failure. Leaves the knowledge base as it found it.

Usage:
    python scripts/smoke_test.py                       # http://localhost:8000
    python scripts/smoke_test.py --url http://host:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid

import httpx

## Chat session id used by all smoke-test questions (history is deleted at the end).
SESSION = f"smoke-{uuid.uuid4().hex[:8]}"


def check(name: str, condition: bool, detail: str = "") -> None:
    """!
    @brief Print one check result and stop the script with exit code 1 if it failed.
    @param name Check name.
    @param condition True if the check passed.
    @param detail Optional detail printed after the name.
    """
    print(f"[{'ok' if condition else 'FAIL':>4}] {name}" + (f" - {detail}" if detail else ""))
    if not condition:
        raise SystemExit(1)


def ask(api: httpx.Client, question: str, mode: str) -> dict:
    """!
    @brief Ask a question through POST /chat in the smoke-test session.
    @param api HTTP client bound to the API.
    @param question The question.
    @param mode Pipeline, "v1" or "v2".
    @return The chat response.
    """
    response = api.post("/chat", json={"question": question, "mode": mode, "session_id": SESSION})
    response.raise_for_status()
    return response.json()


def main() -> int:
    """!
    @brief Run all checks against the API given by --url.
    @return Exit code 0 (failures exit early through check()).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    started = time.perf_counter()

    with httpx.Client(base_url=args.url, timeout=300) as api:
        try:
            health = api.get("/health").json()
        except httpx.ConnectError:
            check("API reachable", False, f"nothing listening on {args.url}; start it with .\\run.ps1")
        db = health["components"]["database"]
        check(
            "health",
            health["status"] == "ok" and db["chunks"] > 0,
            f"{db['documents']} documents, {db['chunks']} chunks",
        )

        for mode in ("v1", "v2"):
            answer = ask(api, "How is customer churn rate calculated?", mode)
            check(
                f"chat {mode}",
                not answer["insufficient_evidence"] and len(answer["citations"]) > 0,
                f"{len(answer['citations'])} citations, route={(answer['route'] or {}).get('route')}",
            )

        refusal = ask(api, "What is the CEO's favourite colour?", "v2")
        check("unanswerable question is declined", refusal["insufficient_evidence"])

        numeric = ask(api, "What was total revenue by region in 2025?", "v2")
        check("chat routes numeric question to analytics", len(numeric["analytics"]) > 0)

        with api.stream("POST", "/chat/stream", json={"question": "What is RAG?", "session_id": SESSION}) as stream:
            events = [json.loads(line)["type"] for line in stream.iter_lines() if line.strip()]
        check("streaming", events[0] == "start" and events[-1] == "end", f"{len(events)} events")

        result = api.post("/analytics/query", json={"question": "Top 3 categories by revenue"}).json()
        check("analytics query", len(result.get("table", [])) == 3, result.get("summary", "")[:80])

        for strategy in ("semantic", "keyword", "hybrid", "graph"):
            hits = api.post("/retrieval/search", json={"query": "vector database", "strategy": strategy}).json()
            check(f"retrieval {strategy}", len(hits["results"]) > 0, f"{sum(hits['timings_ms'].values()):.0f} ms")

        graph = api.post("/retrieval/graph-search", json={"query": "churn rate"}).json()
        check("graph search", len(graph["entities"]) > 0, f"{len(graph['facts'])} facts")

        marker = uuid.uuid4().hex
        content = f"# Smoke test\n\nThe smoke test marker is {marker}. It verifies upload and deletion.\n"
        upload = api.post(
            "/documents/upload",
            files={"files": (f"smoke_{marker[:8]}.md", content.encode(), "text/markdown")},
            data={"category": "smoke-test"},
        )
        upload.raise_for_status()
        doc_id = upload.json()["results"][0]["document_id"]
        try:
            hits = api.post("/retrieval/search", json={"query": marker, "strategy": "keyword"}).json()
            check("upload is searchable", any(h["document_id"] == doc_id for h in hits["results"]))
        finally:
            check("delete document", api.delete(f"/documents/{doc_id}").status_code == 204)

        history = api.get("/chat/history", params={"session_id": SESSION}).json()
        check("chat history", len(history["messages"]) >= 2, f"{len(history['messages'])} messages")
        api.delete("/chat/history", params={"session_id": SESSION})

    print(f"\nAll checks passed in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
