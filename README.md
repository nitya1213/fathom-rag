# Fathom

[![CI](https://github.com/nitya1213/fathom-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nitya1213/fathom-rag/actions/workflows/ci.yml)

A reusable, domain-independent question-answering assistant over any document collection (PDF,
TXT, Markdown) and any tabular dataset (CSV). It answers with **citations to the exact passages
used**, declines when the knowledge base does not contain the answer, and computes numbers with
validated pandas operations instead of letting a language model produce them.

Nothing in the code is tied to a company or subject: documents are categorised by folder, the
analytics vocabulary (measures, dimensions, synonyms, ratios) comes from a schema file next to the
CSV or is inferred from its columns, and UI examples are generated from the data.

The project is built as one codebase with two explainable versions:

| | Version 1 - foundational RAG | Version 2 - advanced RAG |
|---|---|---|
| Retrieval | Dense vector search (MiniLM embeddings, Qdrant) | Hybrid BM25 + vector with Reciprocal Rank Fusion, optional cross-encoder reranking |
| Orchestration | Fixed pipeline | Rule-based query router, controlled tool-using agent, multi-step decomposition |
| Knowledge | Text chunks | Text chunks + knowledge graph (NetworkX, multi-hop paths) |
| Numbers | Not supported | Structured analytics engine (whitelisted pandas operations) |
| Evidence gate | Cosine similarity threshold | Cross-encoder relevance threshold + context filtering |

Both versions share ingestion, citations, the answer validator, conversation history and the
insufficient-evidence refusal. Select with `mode="v1"` / `mode="v2"` in the API or the UI.

The bundled knowledge base is **synthetic** and company-independent: 29 documents in four domains
(technology and software engineering, AI and ML, business and analytics, operations and project
management; 25 Markdown/TXT, 4 PDF) and a retail sales dataset (11,232 weekly rows for 2025:
region, channel, category, product, customer segment; units, orders, sessions, revenue, cost). No
real or confidential data is used.

---

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Router}
    R -->|documents| H["Hybrid retrieval<br/>BM25 + vectors (RRF)"]
    R -->|numbers| A["Analytics engine<br/>validated pandas ops"]
    H --> X[Cross-encoder rerank] --> G{Evidence gate}
    G -->|enough evidence| W["Answer generator<br/>extractive or LLM"]
    G -->|not enough| N[Declines to answer]
    A --> W
    W --> V[Citation + claim validator] --> OUT[Answer with citations]
```

Documents are chunked, embedded (MiniLM) and stored in SQLite + Qdrant, with entities and relations
in a NetworkX knowledge graph. FastAPI serves everything; the Streamlit UI is a thin client over the
API. Component-level detail is in [`docs/architecture.md`](docs/architecture.md).

## Quick start (Windows)

Requirements: Windows 10/11, ~2 GB disk for PyTorch and the two models. No API key, no GPU.

```powershell
winget install --id astral-sh.uv -e      # once; open a new terminal afterwards
git clone https://github.com/nitya1213/fathom-rag.git
cd fathom-rag
powershell -ExecutionPolicy Bypass -File .\setup.ps1   # Python 3.11 venv, CPU PyTorch, pinned deps, sample index
powershell -ExecutionPolicy Bypass -File .\run.ps1     # API on :8000, UI on :8501, opens the browser
```

`setup.ps1` installs from `requirements.lock` (every transitive version pinned) and indexes the
sample documents; the first run downloads two small models (~100 MB). `run.ps1` stops both servers
on Ctrl+C. Verify an install with `.venv\Scripts\python.exe scripts\smoke_test.py` while the app is
running (15 end-to-end checks, leaves the data unchanged).

<details>
<summary>macOS / Linux, or manual setup</summary>

```bash
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.lock
cp .env.example .env
python scripts/ingest_documents.py                 # index data/sample_documents
uvicorn app.main:app --port 8000                   # http://127.0.0.1:8000/docs
streamlit run frontend/streamlit_app.py            # second terminal, http://127.0.0.1:8501
```
</details>

The commands below assume the virtual environment is active (`.\.venv\Scripts\Activate.ps1` on
Windows).

The sample data is committed; `python scripts/generate_sample_data.py` regenerates the CSV, its
schema file and the four PDFs byte-for-byte (fixed seed and PDF metadata), so document and chunk IDs
stay stable.

**Using your own data.** Put documents in a folder (one sub-folder per category) and run
`python scripts/ingest_documents.py --path my_docs/` (`--prune` also removes indexed documents that
are no longer in the folder). Point `ANALYTICS_DATASET_PATH` at any tidy CSV; add
`<name>.schema.json` beside it to declare synonyms, units and derived measures
(see `data/structured/retail_sales.schema.json`), or let the schema be inferred. `DATA_DIR` selects
where the index lives, so several knowledge bases can be kept side by side.

**Embedded Qdrant is single-process.** With `QDRANT_URL` unset, vectors are stored in `<DATA_DIR>/qdrant`
and only one process can open them. Run the ingestion/evaluation scripts while the app is stopped
(Ctrl+C in the `run.ps1` window), or use the equivalent API endpoints / UI pages while it runs, or
point `QDRANT_URL` at a Qdrant server. Alternatively set `AUTO_INGEST_SAMPLES=true` and the API indexes the sample documents itself
on first start.

### Optional: an LLM

Without an LLM (`LLM_PROVIDER=none`, the default) answers are composed **extractively**: the
cross-encoder selects the source sentences that best answer the question and each is cited. This is
fully grounded but cannot paraphrase or synthesise. To generate answers with an LLM, set these in
`.env` and restart:

```ini
# Any OpenAI-compatible endpoint (OpenAI, vLLM, LM Studio, gateways...)
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini

# or a local Ollama server (ollama pull llama3.1:8b)
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
```

Keys are read from the environment / `.env` only (never hard-coded; `.env` is git-ignored). LLM
output still goes through citation sanitising and the validator, and the extractive generator is the
fallback if the LLM call fails. The LLM-based planner (`use_agent=true`), LLM routing
(`ROUTER_USE_LLM=true`) and follow-up query rewriting are only active when a provider is configured.

## Docker

```bash
docker compose up --build
```

Starts Qdrant (server mode), the API (port 8000) and the Streamlit UI (port 8501). On first start
the API downloads the models into a cached volume and indexes the sample documents. Runtime state
(SQLite, uploads, graph, evaluation results) lives in the `app_data` volume.
*The Docker setup has not been built or run yet; the local setup above is the tested path.*

## Using it

**UI pages** (Streamlit, all values come from the API):

- **Chat** - V1/V2 mode, retrieval strategy (auto/semantic/keyword/hybrid/graph), reranker and agent
  toggles, top-k, document filter, streaming. Each answer shows badges for the route, the
  generation mode (an explicit "extractive mode" label with its limitations when no LLM is
  configured), faithfulness ("n/m claims", or "not calculated") and completeness; citations with
  the claims each one supports; a claim-level check; analytics results with charts; retrieved
  passages and scores; graph facts; and a "How this answer was produced" panel (query analysis,
  route, strategy, reranker status, evidence check, per-part coverage incl. additional retrieval,
  sources cited / not cited, a concise tool-call table, pipeline steps, timings). Model
  chain-of-thought is never shown.
- **Documents** - upload (PDF/TXT/MD, category and tags), list, inspect chunks, delete, re-index.
- **Retrieval inspector** - run several strategies side by side; explore graph entities and paths.
- **Analytics** - natural-language questions or a structured query builder whose measures,
  dimensions, filter values and examples all come from the dataset schema.
- **Evaluation** - run the evaluation suite and browse previous runs.

**API** (FastAPI; interactive docs at `http://127.0.0.1:8000/docs`):

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Component status (vector store, DB, models, LLM, graph, dataset) |
| POST | `/documents/upload` | Upload and index one or more files (`multipart/form-data`) |
| GET | `/documents` | List documents and ingestion status |
| GET | `/documents/{id}` | Metadata, optionally `?include_chunks=true` |
| DELETE | `/documents/{id}` | Remove a document from SQLite, Qdrant and the graph |
| POST | `/documents/reindex` | Re-embed (optionally re-chunk / recreate the collection) |
| POST | `/chat` | Ask a question; returns answer, citations, contexts, route, query analysis, coverage, quality (faithfulness / completeness), generation mode, sources, validation, timings |
| POST | `/chat/stream` | Same, streamed as NDJSON events (`start`, `token`..., `end`) |
| GET/DELETE | `/chat/history` | Read or clear a session's history (`?session_id=`) |
| POST | `/retrieval/search` | Inspect semantic / keyword / hybrid / graph retrieval |
| POST | `/retrieval/graph-search` | Entity linking, multi-hop facts and paths |
| GET | `/retrieval/graph/entities` | Most connected graph entities |
| POST | `/analytics/query` | Natural-language or structured analytics query |
| GET | `/analytics/dataset` | Dataset schema, size, preview and generated example questions |
| GET | `/analytics/examples` | Example questions generated from the dataset schema |
| POST | `/evaluation/run` | Run the evaluation suite (optionally for selected categories) |
| GET | `/evaluation/questions` | Labelled evaluation questions (`?category=`, `?domain=`) |
| GET | `/evaluation/results` | Previous evaluation runs |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType application/json `
  -Body '{"question": "How is customer churn rate calculated?", "mode": "v2"}'
```

Errors are returned as `{"error": code, "message": ..., "details": ...}`; stack traces are logged,
never returned.

## Tests

```powershell
pytest                          # 210 offline tests: hashing embeddings, lexical reranker, mock LLM, in-memory Qdrant
pytest -m slow                  # 7 tests with the real MiniLM embedder and cross-encoder
ruff check .; ruff format --check .
python scripts/smoke_test.py    # end-to-end checks against the running app
```

No test calls a paid API; LLM providers are tested against `httpx.MockTransport`.

## Evaluation

```powershell
python scripts/validate_eval_dataset.py   # dataset integrity: counts, IDs, evidence present, analytics reproducible
python scripts/evaluate_rag.py --k 5      # API stopped (embedded Qdrant), or POST /evaluation/run
```

The labelled dataset has **80 questions** (15 factual, 10 conceptual, 15 multi-document,
10 comparison, 10 summarization, 10 analytical, 5 multi-hop, 5 unanswerable) with verbatim evidence
excerpts, relevant document and chunk IDs, and 14 structured-data questions whose expected values
come from independent pandas code. Measured on the bundled corpus (29 documents, 233 chunks;
extractive generator, no LLM, no LLM judge):

| Retrieval (70 questions with document evidence) | Recall@5 | Hit@1 | MRR@5 | Evidence recall@5 | Latency |
|---|---|---|---|---|---|
| Basic vector (V1) | 0.921 | 0.900 | 0.929 | 0.921 | 24 ms |
| Hybrid BM25 + vector (RRF) | 0.957 | 0.886 | 0.933 | 0.960 | 5 ms |
| Hybrid + cross-encoder rerank (V2) | 0.960 | 0.943 | 0.968 | 0.963 | 531 ms |
| Graph + hybrid + rerank | 0.960 | 0.943 | 0.968 | 0.963 | 523 ms |

| Answers (k=5) | Keyword recall | Faithfulness | Completeness | Citation correctness | Unanswerable declined | False refusals | Dataset questions exact |
|---|---|---|---|---|---|---|---|
| V1 basic RAG | 0.718 | 0.986 | 0.773 | 0.960 | 2 / 5 | 3 / 75 | 0 / 5 |
| V2 advanced RAG | 0.819 | 0.986 | 0.985 | 0.961 | 4 / 5 | 1 / 75 | 5 / 5 |

Faithfulness = share of checkable claims supported by their cited passages (not calculated for
refusals). Completeness = share of the parts of comparison / multi-part questions (33 questions)
that the answer addresses with cited evidence; the two are reported separately because an answer
can be fully supported yet one-sided. Reranking improves the top rank; the evidence gate, the
analytics engine and per-part retrieval with a coverage check are V2's largest gains (keyword
recall 0.750 -> 0.819 from the coverage work alone; comparisons 0.867 -> 0.950, summaries 0.500 ->
0.733). Multi-document retrieval for a single query remains the weakest area (recall@5 0.77-0.87),
and the knowledge graph does not change retrieval results on this corpus. The questions were
written for this corpus and the query-analysis heuristics were developed against them, so the
numbers are optimistic. See [`docs/evaluation.md`](docs/evaluation.md) for every configuration, k=1/3/5,
per-category and per-domain results, the failure analysis, the optional LLM judge and its
limitations.

## Project layout

```
app/
  api/            FastAPI routes, request/response schemas, composition root (dependencies.py)
  core/           settings, logging, exceptions, shared models, text utilities
  ingestion/      loaders (PDF/TXT/MD), parser, cleaner, structure-aware chunker, pipeline
  embeddings/     sentence-transformers and hashing providers, embedding cache
  retrieval/      Qdrant store, vector / BM25 / hybrid retrievers, reranker, evidence gate
  graph/          rule-based entity & relation extraction, NetworkX store, graph retriever
  agents/         query router, tool registry, orchestrator (deterministic + LLM planner), decomposition
  analytics/      dataset schema (file or inferred), validated query model, pandas engine, parser
  generation/     LLM providers, prompts, grounded/extractive answer generator, validator
  evaluation/     dataset model and evidence matching, metrics, evaluation runner and report
  persistence/    SQLAlchemy models and repositories (documents, chunks, chat, evaluation runs)
  services/       use cases: documents, retrieval, chat (V1/V2 workflows), analytics
frontend/         Streamlit app, API client and page views
scripts/          ingest_documents, rebuild_index, evaluate_rag, validate_eval_dataset, smoke_test,
                  generate_sample_data, analytics_reference (independent pandas answers)
setup.ps1, run.ps1  Windows setup and launcher; requirements.lock pins every dependency
data/             sample_documents/<domain>/, structured CSV + schema, evaluation dataset
tests/            unit, integration and evaluation tests
docs/             architecture, RAG pipeline, advanced features, evaluation
```

## Documentation

- [`docs/architecture.md`](docs/architecture.md) - components, data flow, storage, design decisions
- [`docs/rag_pipeline.md`](docs/rag_pipeline.md) - Version 1 step by step
- [`docs/advanced_features.md`](docs/advanced_features.md) - Version 2 features and their trade-offs
- [`docs/evaluation.md`](docs/evaluation.md) - methodology, results, caveats

## Limitations

- **Multi-document retrieval.** When one document matches a question well it fills the top k and a
  second required document can drop out (single-query recall@5 0.77-0.87). V2 compensates by
  searching each part of the question and retrying parts without evidence, but it only splits
  questions whose grammar shows the parts (comparisons, "X and Y", several questions, "summarise
  A and B").
- **Query analysis is rule-based.** Comparison items, sub-questions and summary topics are found
  with English grammar patterns; unusual phrasing falls back to a single-part question (no
  completeness score, no per-part retry).
- **Extraction is rule-based.** Graph entities and relations come from generic patterns ("X is
  derived from Y"); unusual phrasing yields fewer relations and tables produce noisy ones. On the
  bundled corpus the graph does not improve retrieval metrics.
- **Extractive mode cannot synthesise or calculate.** Without an LLM, answers are quoted source
  sentences grouped into one section per item / part: faithful, but they cannot build a comparison
  table, condense a section, resolve which quoted fact applies to a scenario (Q75 quotes SEV2/SEV3
  response times for a SEV1 incident) or do arithmetic on document facts (e.g. a PERT estimate).
  The UI labels this mode and lists these limitations. With an LLM, the prompt asks for a cited
  comparison table / sections; that path is tested with a mock LLM only - no LLM results are
  reported.
- **The validator and completeness metric are lexical.** They check citation validity, word overlap,
  that every number appears in the sources and that each part is mentioned by a cited claim; they
  cannot detect a claim that reuses source words with a different meaning, or a cited sentence that
  mentions a part without answering it.
- **Near-miss questions.** V2's cross-encoder gate declines 4 of 5 unanswerable questions but
  answers "What is the maximum upload size?" with the documented maximum *page* size. V1's cosine
  gate is weaker still (2 of 5).
- **Reranking costs latency.** About 0.5 s per query on CPU for 20 candidates.
- **Analytics questions** are parsed by rules into a fixed set of operations (aggregate, rank,
  share, trend, period comparison, distinct count, describe); anything else is refused rather than
  guessed. Parsing is English-only.
- **Embedded Qdrant** allows a single process; use a Qdrant server for multi-process deployments.
- **No authentication** on the API; it is intended for local or private-network use. CORS is off
  unless `CORS_ORIGINS` is set.
