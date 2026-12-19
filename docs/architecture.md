# Architecture

## Overview

```mermaid
flowchart LR
    UI["Streamlit UI<br/>frontend/"] -->|HTTP / NDJSON| API["FastAPI<br/>app/api"]
    API --> DS[DocumentService]
    API --> CS[ChatService]
    API --> RS[RetrievalService]
    API --> AS[AnalyticsService]
    API --> EV[EvaluationRunner]

    DS --> ING[IngestionPipeline]
    ING --> SQL[(SQLite<br/>documents, chunks,<br/>chat, eval runs)]
    ING --> QD[(Qdrant<br/>chunk vectors)]
    ING --> KG[(Knowledge graph<br/>NetworkX JSON)]

    CS --> RT[QueryRouter]
    CS --> AG[AgentOrchestrator]
    AG --> TOOLS[ToolRegistry]
    TOOLS --> RS
    TOOLS --> GR[GraphRetriever]
    TOOLS --> AS
    CS --> GATE[EvidenceGate]
    CS --> GEN[AnswerGenerator]
    GEN --> LLM["LLMProvider<br/>(OpenAI-compatible / Ollama / none)"]
    GEN --> VAL[AnswerValidator]

    RS --> VR[VectorRetriever] --> QD
    RS --> KR[KeywordRetriever BM25] --> SQL
    RS --> GR --> KG
    RS --> RR[CrossEncoder reranker]
    AS --> CSV[("structured dataset<br/>CSV + optional schema.json")]
```

The code follows a layered structure:

| Layer | Package | Responsibility |
|---|---|---|
| Interface | `app/api`, `frontend/` | HTTP contract, validation, error mapping; Streamlit pages using only the API |
| Use cases | `app/services` | Document lifecycle, retrieval, the V1/V2 chat workflows, analytics |
| Domain components | `app/ingestion`, `retrieval`, `graph`, `agents`, `analytics`, `generation`, `evaluation` | Each capability in isolation, testable without the API |
| Infrastructure | `app/persistence`, `app/retrieval/vector_store.py`, `app/graph/graph_builder.py`, `app/generation/llm_provider.py` | SQLite, Qdrant, graph storage, LLM HTTP clients |
| Cross-cutting | `app/core` | Settings (pydantic-settings), structured logging, typed exceptions, shared models |

### Composition root

`app/api/dependencies.py::AppContainer` builds every component once from `Settings` and wires them
together. Tests build the same container with deterministic substitutes (hashing embeddings, lexical
reranker, mock LLM, in-memory Qdrant) instead of patching globals, so integration tests exercise the
real wiring.

## Data flow

### Ingestion (`app/ingestion/pipeline.py`)

1. **Validate** extension and size (`MAX_UPLOAD_MB`), hash the content (SHA-256).
   The document ID is `doc_<first 16 hex chars of the hash>`.
2. **Duplicate check**: identical content is skipped unless `force=True`.
3. **Load** with a format-specific loader: PyMuPDF for PDF (one page per unit, so page numbers
   survive into citations), plain read for TXT/Markdown.
4. **Clean** (`cleaner.py`): normalise whitespace and Unicode, remove repeated page headers/footers.
5. **Chunk** (`chunker.py`): structure-aware - split at headings, pack whole paragraphs up to
   `CHUNK_SIZE` characters (900), fall back to sentence/word splits, add `CHUNK_OVERLAP` (150)
   characters of trailing whole sentences. Chunks never cross page or section boundaries.
6. **Embed** in batches through `EmbeddingService` (LRU cache keyed by text hash).
7. **Store**: chunk rows in SQLite, vectors + payload in Qdrant (payload indexes on `document_id`,
   `category`, `document_type` for filtering), entities/relations in the knowledge graph.
8. **Versioning**: uploading a file with an existing name indexes the new version first, then
   removes the old one. On failure the document is marked `failed` and partial vectors and graph
   data are removed.

Chunk IDs are deterministic UUIDv5 values of `document_id:chunk_index`, so re-indexing produces the
same IDs and Qdrant point IDs stay valid.

### Question answering (`app/services/chat_service.py`)

```mermaid
flowchart TD
    Q[Question + session] --> H[Load history, rewrite follow-up into standalone query]
    H --> M{mode}
    M -->|v1| V1[Vector top-k] --> G1[Cosine evidence gate]
    M -->|v2| QA[Query analysis: answer type, structure, parts] --> R[Router] --> U{route}
    U -->|unsupported| OOS[Scoped refusal]
    U -->|analytics| A[run_analytics tool] --> AA[Answer from computed result, cited A1]
    U -->|other| P[Deterministic or LLM tool plan] --> F[Fuse evidence across steps]
    F --> CV[Coverage check per part; retry uncovered parts] --> FC[Coverage-aware context selection] --> G2[Evidence gate]
    G1 --> D{sufficient?}
    G2 --> D
    D -->|no| REF[Insufficient-evidence message]
    D -->|yes| GEN[Generate: LLM or extractive] --> VAL[Sanitise citations, validate]
    VAL -->|unsupported| REJ[Withhold answer]
    VAL --> OUT[Answer + citations + faithfulness / completeness + trace]
```

If anything in the V2 workflow raises, `ChatService.prepare` logs it and falls back to standard
hybrid RAG, recording the fallback in the reasoning steps (`fallback_used=true`).

## Storage

| Store | What | Notes |
|---|---|---|
| SQLite (`{DATA_DIR}/app.db`, SQLAlchemy 2) | Documents, chunks (text + metadata), chat messages, evaluation runs | WAL mode; `DATABASE_URL` can point to another SQLAlchemy database |
| Qdrant (`{DATA_DIR}/qdrant` embedded, or `QDRANT_URL`) | One point per chunk: 384-d cosine vector + payload | Embedded mode allows one process; server mode (`QDRANT_URL`) in Docker and for several processes |
| Knowledge graph (`{DATA_DIR}/graph/knowledge_graph.json`) | `MultiDiGraph` of entities and typed relations with per-document provenance | Loaded into memory; a Neo4j store could replace `NetworkXGraphStore` by implementing its public methods |
| BM25 index | In-memory, built from SQLite chunks | Rebuilt automatically when the corpus fingerprint changes |
| Uploads (`{DATA_DIR}/uploads`) | Original files | Used by re-chunking |
| Structured dataset (`ANALYTICS_DATASET_PATH`) | CSV plus optional `<name>.schema.json` | Read-only; loaded into pandas on first use |

`DATA_DIR` defaults to `data/`; several knowledge bases can be kept side by side by pointing it at
different directories.

SQLite is the source of truth for chunk text; Qdrant and BM25 are indexes over it. This is why
`/documents/reindex` can rebuild vectors (and, with `rechunk`, chunks) from stored data.

## Running and deployment

![Deployment: local on Windows (setup.ps1, run.ps1), local on macOS or Linux (setup.sh, run.sh), or Docker (qdrant, api and frontend containers); GitHub Actions tests all three and publishes the image](images/deployment.png)

The same code runs in three ways. Only the storage and process layout differ:

| | Windows (local) | macOS / Linux (local) | Docker (any OS) |
|---|---|---|---|
| Setup | `setup.ps1` | `setup.sh` | `docker compose pull` or `--build` |
| Launch | `run.ps1` | `run.sh` | `docker compose up` |
| Processes | uvicorn + Streamlit, started and stopped together | same | three containers: `qdrant`, `api`, `frontend` |
| Qdrant | embedded, files in `{DATA_DIR}/qdrant` | embedded | server mode (`QDRANT_URL=http://qdrant:6333`) |
| Runtime data | `data/` in the repository folder | `data/` | Docker volumes `app_data`, `qdrant_storage`, `model_cache` |
| PyTorch | CPU wheel | CPU wheel; the lock's CUDA packages are skipped on Linux | CPU wheel, CUDA packages skipped |

All three install from the same `requirements.lock`, so every package has the same version. CI
runs the real setup and launch scripts on Windows, Ubuntu and macOS and smoke-tests the running app.
A separate job does the same for the Docker stack. Each push to `main` publishes the image to
`ghcr.io/nitya1213/fathom-rag`.

The UI always reaches the API over HTTP (`API_BASE_URL`): `http://127.0.0.1:8000` locally,
`http://api:8000` between containers. The launchers use `127.0.0.1` rather than `localhost`,
because Windows resolves `localhost` to the IPv6 address first while uvicorn listens on IPv4.

## Key design decisions

**Rules first, LLM only where it adds value.** Routing, graph extraction, analytics parsing and
question decomposition are deterministic: free, fast, reproducible and unit-testable. The LLM is
used for answer wording and, optionally, for low-confidence routing, tool planning and follow-up
rewriting. Every LLM-dependent path has a deterministic fallback.

**The evidence gate runs before generation.** The cheapest hallucination control is not asking a
model to answer from irrelevant context. V2 uses the cross-encoder's relevance logit, which
separates relevant from irrelevant passages much better than cosine similarity on this corpus.

**Numbers never come from the LLM.** Analytical questions are parsed into a validated
`AnalyticsQuery` (whitelisted operations; measures, dimensions and filter values checked against the
dataset schema) and executed by explicit pandas code. Results are injected as `[A1]` evidence; the
validator flags any number in an answer that does not appear in the evidence.

**Nothing is tied to one domain.** The code contains no company names, business terms, document
names or domain-specific question templates:

| What | Where it comes from |
|---|---|
| Documents and their categories | Any folder of PDF/TXT/Markdown files; the first sub-folder name becomes the category (`ingest_documents.py`, auto-ingestion) |
| Analytics vocabulary (measures, dimensions, synonyms, units, derived ratios) | `<dataset>.schema.json` next to the CSV, or inferred from column types when absent (`app/analytics/schema.py`) |
| Recognised filter values ("West", "Online", ...) | The distinct values of the dataset's dimension columns at load time |
| Example questions in the UI | Generated from the schema (`AnalyticsService.example_questions`) and the evaluation dataset (`GET /evaluation/questions`) |
| Router cues | Generic question forms (comparison, relationship, identifier, aggregation, dates); the dataset cue is supplied by the parser from the schema |
| Graph extraction | Generic relation verbs ("is calculated using", "feeds into", "depends on") and noun-phrase patterns |
| Evaluation labels | A document manifest (stable IDs -> files) and verbatim evidence excerpts in the dataset file |

Swapping in a different corpus and CSV needs no code change; `tests/unit/test_analytics.py` runs
the engine and parser on an unrelated support-ticket dataset with no schema file.

**The agent only gathers evidence.** Tools have Pydantic argument schemas, there are no shell, SQL
or code-execution tools, steps are capped (`AGENT_MAX_STEPS`), repeated calls are refused, and the
final answer always goes through the same grounded generator and validator.

**Provider abstraction over plain HTTP.** `OpenAICompatibleProvider` targets any
`/chat/completions` server and `OllamaProvider` targets `/api/chat`; both are tested with
`httpx.MockTransport`. With no provider the system still works in extractive mode.

**Explainability in the response.** Every chat response contains the route and reason, the
retrieval query, contexts with per-retriever scores and ranks, graph facts and paths, analytics
calculations, the agent tool trace, the evidence assessment, validation verdict and timings.

## Error handling and security

- Typed `AppError` subclasses map to HTTP status codes with a stable JSON body
  (`error`, `message`, `details`); unexpected exceptions return a generic 500 and are logged with
  the stack trace server-side only.
- Upload validation: extension whitelist, size limit, empty/unparseable files rejected without side
  effects.
- Secrets come only from environment variables (`SecretStr` in settings, never logged).
- Prompt-injection phrasing ("ignore previous instructions") is routed to a refusal; retrieved text
  is placed in delimited, numbered context blocks, and the system prompt restricts answers to them.
- The API has no authentication: it is intended for local or private-network use. CORS is off
  unless `CORS_ORIGINS` lists the allowed origins.

## Scaling notes

The components are sized for a demo corpus. The interfaces are where they would change:
BM25 would move to Qdrant sparse vectors or OpenSearch (`KeywordRetriever`), the graph to Neo4j
(`NetworkXGraphStore`), SQLite to Postgres (`DATABASE_URL`), embedded Qdrant to a Qdrant cluster
(`QDRANT_URL`), and ingestion to a background job queue.
