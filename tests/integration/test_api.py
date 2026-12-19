"""!
@file test_api.py
@brief HTTP API: every documented endpoint, error handling and response contracts.
@author nitya
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient


def _doc_id(client: TestClient, name: str) -> str:
    """! @brief Look up a document id by file name through GET /documents."""
    return next(d["document_id"] for d in client.get("/documents").json() if d["name"] == name)


def test_health_reports_components(client: TestClient):
    """! @brief /health reports the vector store, database and LLM components."""
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["components"]["vector_store"]["status"] == "ok"
    assert body["components"]["database"]["documents"] == 29
    assert body["components"]["llm"]["provider"] == "mock"


def test_upload_list_get_delete_cycle(client: TestClient):
    """! @brief Upload, duplicate detection, detail with chunks, delete, then 404."""
    files = [("files", ("notes.txt", b"Expense claims are approved by the Finance Desk within 3 days.", "text/plain"))]
    response = client.post("/documents/upload", files=files, data={"category": "finance", "tags": "expenses,approvals"})
    assert response.status_code == 201
    result = response.json()["results"][0]
    assert result["status"] == "indexed" and result["chunks"] == 1

    again = client.post("/documents/upload", files=files)
    assert again.status_code == 200 and again.json()["results"][0]["status"] == "duplicate"

    detail = client.get(f"/documents/{result['document_id']}", params={"include_chunks": True}).json()
    assert detail["tags"] == ["expenses", "approvals"] and detail["vector_count"] == 1 and detail["chunks"]

    assert client.delete(f"/documents/{result['document_id']}").status_code == 204
    assert client.get(f"/documents/{result['document_id']}").status_code == 404


def test_upload_errors(client: TestClient):
    """! @brief Unsupported types return 415 and broken PDFs 422, without leaking tracebacks."""
    bad_type = client.post("/documents/upload", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert bad_type.status_code == 415 and bad_type.json()["error"] == "unsupported_file_type"
    fake_pdf = client.post("/documents/upload", files=[("files", ("x.pdf", b"not a pdf", "application/pdf"))])
    assert fake_pdf.status_code == 422
    assert "Traceback" not in fake_pdf.text


def test_reindex_endpoint(client: TestClient):
    """! @brief POST /documents/reindex re-indexes the requested document."""
    doc_id = _doc_id(client, "business_kpi_handbook.md")
    body = client.post("/documents/reindex", json={"document_ids": [doc_id]}).json()
    assert body["reindexed"] == [doc_id] and body["failed"] == []


def test_chat_and_history(client: TestClient):
    """! @brief /chat answers with citations and timings, and the history can be read and deleted."""
    response = client.post(
        "/chat", json={"question": "When is a post-incident review completed?", "session_id": "api-1"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] and body["citations"] and body["route"]["route"]
    assert body["timings_ms"]["total"] > 0
    history = client.get("/chat/history", params={"session_id": "api-1"}).json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant"]
    assert client.request("DELETE", "/chat/history", params={"session_id": "api-1"}).json()["deleted"] == 2


def test_chat_validation_errors(client: TestClient):
    """! @brief /chat rejects an empty question, a bad session id and an out-of-range top_k with 422."""
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={"question": "hi", "session_id": "bad id!"}).status_code == 422
    assert client.post("/chat", json={"question": "x", "top_k": 500}).status_code == 422


def test_chat_stream_ndjson(client: TestClient):
    """! @brief /chat/stream emits NDJSON start, token and end events."""
    with client.stream("POST", "/chat/stream", json={"question": "What does rule DQ-004 check?"}) as response:
        assert response.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in response.iter_lines() if line]
    assert events[0]["type"] == "start" and events[-1]["type"] == "end"
    assert any(e["type"] == "token" for e in events)


def test_retrieval_search_strategies(client: TestClient):
    """! @brief /retrieval/search works for the semantic, keyword, hybrid and graph strategies."""
    for strategy in ("semantic", "keyword", "hybrid", "graph"):
        body = client.post(
            "/retrieval/search", json={"query": "customer churn rate formula", "strategy": strategy, "top_k": 3}
        ).json()
        assert body["strategy"] == strategy and 0 < len(body["results"]) <= 3
        assert body["results"][0]["document_name"]
        assert "evidence" in body and body["reranker"] in {"applied", "disabled", "unavailable"}


def test_retrieval_filter_by_document(client: TestClient):
    """! @brief A document filter restricts search results to that document."""
    doc_id = _doc_id(client, "data_quality_framework.txt")
    body = client.post("/retrieval/search", json={"query": "freshness", "document_ids": [doc_id]}).json()
    assert {r["document_id"] for r in body["results"]} == {doc_id}


def test_graph_search_endpoint(client: TestClient):
    """! @brief Graph search returns entities, facts and chunks, and the entity listing honours its limit."""
    body = client.post(
        "/retrieval/graph-search", json={"query": "How is the bronze layer related to the gold layer?"}
    ).json()
    assert body["entities"] and body["facts"] and body["graph_stats"]["nodes"] > 0
    assert {"Bronze layer", "Gold layer"} <= {e["label"] for e in body["entities"]}
    assert body["chunks"] and {"rank", "document_name", "text", "scores"} <= set(body["chunks"][0])
    entities = client.get("/retrieval/graph/entities", params={"limit": 5}).json()
    assert len(entities["entities"]) == 5


def test_analytics_endpoint_nl_and_structured(client: TestClient):
    """!
    @brief /analytics/query handles natural-language and structured queries and rejects invalid ones; dataset and
           examples endpoints work.
    """
    nl = client.post("/analytics/query", json={"question": "Which region has the highest total revenue?"}).json()
    assert nl["operation"] == "rank" and nl["table"]
    structured = client.post(
        "/analytics/query",
        json={
            "query": {
                "operation": "aggregate",
                "metric": "revenue",
                "aggregation": "mean",
                "filters": {"region": ["West"]},
            }
        },
    ).json()
    assert structured["operation"] == "aggregate" and structured["value"] > 0
    unknown = client.post("/analytics/query", json={"query": {"operation": "aggregate", "metric": "salary"}})
    assert unknown.status_code == 422 and "Traceback" not in unknown.text
    bad = client.post("/analytics/query", json={"query": {"operation": "drop_table"}})
    assert bad.status_code == 422
    assert client.post("/analytics/query", json={}).status_code == 422
    dataset = client.get("/analytics/dataset", params={"rows": 3}).json()
    assert dataset["info"]["rows"] > 0 and len(dataset["preview"]) == 3
    assert {d["name"] for d in dataset["info"]["dimensions"]} >= {"region", "channel"}
    examples = client.get("/analytics/examples", params={"limit": 3}).json()["examples"]
    assert examples == dataset["examples"][:3]


def test_evaluation_run_and_results(client: TestClient):
    """!
    @brief /evaluation/run returns bounded metrics for the chosen configurations and the run appears in
           /evaluation/results.
    """
    run = client.post(
        "/evaluation/run",
        json={
            "k": 3,
            "limit": 4,
            "retrieval_configs": ["v1_semantic", "hybrid_rrf"],
            "include_answers": True,
            "answer_configs": ["v2_advanced_rag"],
        },
    )
    assert run.status_code == 200
    report = run.json()
    assert set(report["retrieval"]) == {"v1_semantic", "hybrid_rrf"}
    for metrics in report["retrieval"].values():
        assert all(0.0 <= v <= 1.0 for k, v in metrics["metrics"].items())
    assert report["dataset"]["questions"] == 4 and report["corpus"]["missing_manifest_documents"] == []
    bad = client.post("/evaluation/run", json={"retrieval_configs": ["nope"], "include_answers": False})
    assert bad.status_code == 422
    results = client.get("/evaluation/results").json()
    assert results["runs"][0]["run_id"] == report["run_id"]


def test_evaluation_questions_endpoint(client: TestClient):
    """! @brief /evaluation/questions lists all 80 questions and filters by category."""
    body = client.get("/evaluation/questions").json()
    assert body["total"] == 80
    unanswerable = client.get("/evaluation/questions", params={"category": "unanswerable"}).json()
    assert unanswerable["total"] == 5 and not any(q["answerable"] for q in unanswerable["questions"])
    assert all(q["relevant_documents"] for q in body["questions"] if q["category"] == "multi_document")


def test_unknown_route_and_document(client: TestClient):
    """! @brief Unknown documents and routes return not_found / 404."""
    assert client.get("/documents/doc_missing").json()["error"] == "not_found"
    assert client.get("/nope").status_code == 404


def test_cors_is_off_by_default_and_opt_in(client: TestClient, container, settings):
    """! @brief CORS headers are absent by default and only sent for configured origins."""
    from app.main import create_app

    preflight = {"Origin": "https://evil.example", "Access-Control-Request-Method": "DELETE"}
    assert "access-control-allow-origin" not in client.options("/documents/x", headers=preflight).headers

    settings.cors_origins = "http://localhost:3000"
    with TestClient(create_app(settings=settings, container=container)) as allowed:
        ok = allowed.options("/health", headers={**preflight, "Origin": "http://localhost:3000"})
        assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
        denied = allowed.options("/health", headers=preflight)
        assert "access-control-allow-origin" not in denied.headers
