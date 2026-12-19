<p align="center">
  <img src="docs/images/banner.svg" alt="Fathom: cited answers from your documents and data" width="100%">
</p>

<p align="center">
  <a href="https://github.com/nitya1213/fathom-rag/actions/workflows/ci.yml"><img src="https://github.com/nitya1213/fathom-rag/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/nitya1213/fathom-rag/releases/latest"><img src="https://img.shields.io/github/v/release/nitya1213/fathom-rag?color=2ec4b6" alt="Release"></a>
  <img src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Qdrant-DC244C?logo=qdrant&logoColor=white" alt="Qdrant">
  <img src="https://img.shields.io/badge/runs%20on-CPU%2C%20no%20API%20key-0b3954" alt="Runs on CPU, no API key">
  <a href="https://github.com/nitya1213/fathom-rag/pkgs/container/fathom-rag"><img src="https://img.shields.io/badge/docker-ghcr.io-2496ED?logo=docker&logoColor=white" alt="Docker image on ghcr.io"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#-quick-start"><b>Quick start</b></a> ·
  <a href="#-how-a-question-is-answered"><b>How it works</b></a> ·
  <a href="#-tour-of-the-ui"><b>UI tour</b></a> ·
  <a href="#-evaluation"><b>Evaluation</b></a> ·
  <a href="docs/architecture.md"><b>Docs</b></a>
</p>

Fathom answers questions about a collection of documents (PDF, TXT, Markdown) and a table of data
(CSV). Every sentence in an answer **cites the exact passage it came from**. When the documents
do not contain the answer, Fathom **says so instead of guessing**. Numbers are **computed with
checked pandas operations** and never made up by a language model.

<p align="center">
  <img src="docs/images/ui-chat-answer.png" alt="Fathom answering a comparison question with citations" width="92%">
</p>

<table>
  <tr>
    <td width="33%" valign="top"><h3>📎 Cited answers</h3>Each claim ends with <code>[n]</code>, pointing to the passage, document, section and page it came from.</td>
    <td width="33%" valign="top"><h3>🛑 Honest refusals</h3>An evidence gate runs before any answer is written. Weak evidence means "not in the knowledge base", not a guess.</td>
    <td width="33%" valign="top"><h3>🔀 Hybrid retrieval</h3>BM25 and MiniLM vectors merged with Reciprocal Rank Fusion, then reranked by a cross-encoder.</td>
  </tr>
  <tr>
    <td valign="top"><h3>🧩 Multi-part questions</h3>"Compare A and B" is split into parts. Each part is retrieved on its own and checked for coverage.</td>
    <td valign="top"><h3>📊 Real numbers</h3>Questions about data become a validated query run as explicit pandas code, cited as <code>[A1]</code>.</td>
    <td valign="top"><h3>🔍 Transparent</h3>"How this answer was produced" shows the route, scores, coverage, tool calls and timings.</td>
  </tr>
</table>

<p align="center">
  <b>V2 on the 80-question evaluation set</b><br>
  <code>Recall@5 0.960</code> · <code>Hit@1 0.943</code> · <code>Faithfulness 0.986</code> · <code>Completeness 0.985</code> · <code>Unanswerable declined 4 / 5</code>
</p>

It runs fully on a laptop CPU, with no API key and no GPU. An LLM is optional.

**Contents:**
[Two versions](#-two-versions-one-codebase) ·
[Architecture](#-architecture) ·
[Indexing](#-how-a-document-is-indexed) ·
[Answering](#-how-a-question-is-answered) ·
[Retrieval](#-retrieval-in-detail) ·
[Analytics](#-numbers-from-the-dataset) ·
[UI tour](#-tour-of-the-ui) ·
[Quick start](#-quick-start) ·
[API](#-api) ·
[Evaluation](#-evaluation) ·
[Tests](#-tests) ·
[Code docs](#-code-documentation) ·
[Layout](#-project-layout) ·
[Limitations](#-limitations)

---

## 💡 Two versions, one codebase

The project is one codebase with **two versions**, so the effect of each technique can be measured:

| | Version 1: foundational RAG | Version 2: advanced RAG (default) |
|---|---|---|
| Retrieval | Dense vector search (MiniLM embeddings, Qdrant) | Hybrid BM25 + vectors with Reciprocal Rank Fusion, then cross-encoder reranking |
| Orchestration | Fixed pipeline | Rule-based router, a controlled tool-using agent, splitting questions into parts |
| Knowledge | Text chunks | Text chunks + knowledge graph (NetworkX, multi-hop paths) |
| Numbers | Not supported | Analytics engine (whitelisted pandas operations) |
| Evidence gate | Cosine similarity threshold | Cross-encoder relevance threshold |

Both versions share ingestion, citations, the answer validator, conversation history and the
refusal. Choose one with `mode="v1"` or `mode="v2"` in the API, or with the switch in the UI.

The bundled data is **synthetic** and not tied to any company. It has 29 documents in four domains:
technology, AI and ML, business and analytics, and operations. 25 are Markdown or TXT and 4 are
PDF. There is also a retail sales dataset of 11,232 weekly rows for 2025. No real or confidential
data is used.

---

## 🧱 Architecture

![Architecture: Streamlit and HTTP clients call FastAPI, which calls five services, which use the core components and storage](docs/images/architecture.png)

Fathom is a **layered** application. Each layer only calls the one below it:

| Layer | What it holds | Where |
|---|---|---|
| Presentation | Streamlit UI. A thin client: every value it shows comes from the API. | [`frontend/`](frontend/) |
| API | FastAPI routes, request and response schemas, and error handling. Interactive OpenAPI docs are at `/docs`. | [`app/api/`](app/api/) |
| Services | The use cases: documents, retrieval, chat (V1 and V2 workflows), analytics, evaluation. | [`app/services/`](app/services/), [`app/evaluation/`](app/evaluation/) |
| Core components | Ingestion, retrievers, reranker, router and agent, answer generator and validator, analytics engine. | [`app/`](app/) sub-packages |
| Storage | SQLite (documents, chunks, chat history, evaluation runs), embedded Qdrant (vectors), the knowledge graph as JSON, and the CSV dataset. | `data/` |

All objects are built in one place, the composition root
[`app/api/dependencies.py`](app/api/dependencies.py). Because of this, tests can swap in light
fakes: a hashing embedder, a lexical reranker, a mock LLM and an in-memory Qdrant.

**Models.** Two small CPU models do the work: `all-MiniLM-L6-v2` for 384-dimensional embeddings
and `ms-marco-MiniLM-L-6-v2` as the cross-encoder reranker. Together they are about 100 MB and are
downloaded on the first run. An LLM is **optional** (see [below](#optional-an-llm)). Without one,
answers are built extractively from source sentences.

More detail: [`docs/architecture.md`](docs/architecture.md).

---

## 📥 How a document is indexed

![Ingestion: validate, extract text, clean, chunk; then persist to SQLite, embed into Qdrant, extract entities into the knowledge graph](docs/images/ingestion.png)

1. **Validate.** The file type and size are checked. A SHA-256 hash of the content is the
   document ID, so uploading the same file twice is skipped.
2. **Extract text.** PyMuPDF reads PDFs page by page, so citations can give a page number.
   TXT and Markdown files are decoded as UTF-8.
3. **Clean.** Unicode is normalised, whitespace is tidied, and headers or footers that repeat on
   every PDF page are removed.
4. **Chunk.** Text is split at headings first, then into about 900 characters with 150 characters
   of overlap. Each chunk keeps its section path, for example
   "Retrieval Augmented Generation > Hybrid Retrieval".
5. **Store.** Chunks go to SQLite, their embeddings go to Qdrant, and the entities and relations
   found by rule-based patterns go to the knowledge graph. The graph remembers which document each
   fact came from.

Steps 1 to 4 finish before anything is written, so a bad file never leaves half a document behind.
If a later step fails, the partial vectors and graph data are removed and the document is marked
*failed*. Ingestion, deletion and re-indexing hold a lock, so two identical uploads at the same
moment cannot both insert the same document.

---

## 🧭 How a question is answered

![Question flow: V2 rewrites follow-ups, analyses the question, routes it to hybrid retrieval or the analytics engine, reranks, checks coverage, applies the evidence gate, generates and validates. V1 embeds, searches Qdrant, applies a cosine gate, generates and validates.](docs/images/query-flow.png)

**Version 2** (top lane):

1. **Rewrite follow-ups.** "What about its limitations?" becomes a question that can be searched on
   its own. With an LLM, the LLM rewrites it. Without one, the previous question is put in front of
   it.
2. **Query analysis.** Finds the parts of the question, for example the two items of a comparison
   or the topics of a summary.
3. **Router.** Rules decide whether the question is about documents, numbers or both. With an LLM
   configured, the router can also ask the LLM.
4. **Retrieve each part.** Uses hybrid retrieval and cross-encoder reranking (see
   [next section](#-retrieval-in-detail)).
5. **Coverage check.** If a part has no supporting passage, Fathom searches again for that part
   alone (the dashed loop).
6. **Evidence gate.** If the best reranker score is below the threshold, Fathom refuses.
7. **Generate.** Without an LLM, the cross-encoder picks the source sentences that answer each
   part best, and each is cited. With an LLM, a prompt asks for a cited answer that uses only the
   numbered passages.
8. **Validate.** Citations that point to no passage are removed. Every claim is checked against the
   passage it cites, and so is every number. The result is shown as **faithfulness** (supported
   claims / checkable claims) and **completeness** (covered parts / parts).

**Version 1** (bottom lane) is the baseline: embed the question, take the top k passages from
Qdrant, apply a cosine-similarity gate, generate, validate.

Model chain-of-thought is never shown. The trace lists what the pipeline did, not what a model
"thought".

More detail: [`docs/rag_pipeline.md`](docs/rag_pipeline.md) (V1) and
[`docs/advanced_features.md`](docs/advanced_features.md) (V2).

---

## 🔎 Retrieval in detail

![Retrieval: BM25 and dense search each return 20 candidates, merged by Reciprocal Rank Fusion, reranked by the cross-encoder, top 5 kept, then the evidence gate](docs/images/retrieval.png)

- **BM25** finds exact words: names, codes and rare terms. It uses Lucene-style IDF over the chunk
  text in SQLite (`rank-bm25`).
- **Dense search** finds meaning: synonyms and paraphrases. It embeds the question with MiniLM and
  searches Qdrant by cosine similarity.
- **Reciprocal Rank Fusion (RRF)** merges the two lists by **rank**, not by score, using
  `score(d) = Σ 1 / (60 + rank)`. Cosine scores (0 to 1) and BM25 scores (no upper bound) are on
  different scales, and RRF avoids having to normalise them.
- **Cross-encoder reranking** reads the question and each passage *together*. It is slower than
  the embedding search, which is why it only sees the 20 fused candidates. On the evaluation set it
  raises Hit@1 from 0.886 to 0.943.
- **Graph strategy** (optional) links entities in the question to the knowledge graph. It follows
  relations up to 2 hops away and adds the source chunks of those facts to the fusion.
- **Evidence gate.** The best cross-encoder logit must be at least `MIN_RERANK_SCORE` (default 0).
  V1 uses `MIN_VECTOR_SCORE` (default 0.30) on cosine similarity instead.

The **Retrieval inspector** page runs any of these strategies side by side and shows every
intermediate score:

![Retrieval inspector comparing semantic and hybrid retrieval with vector, pre-rerank and rerank scores](docs/images/ui-retrieval.png)

---

## 📊 Numbers from the dataset

![Analytics: the question is parsed by rules into an AnalyticsQuery, validated, run as explicit pandas code, and returned as a table, summary and chart](docs/images/analytics.png)

Language models are unreliable at arithmetic, so Fathom does not ask them to do any. Instead:

1. A **rule-based parser** maps the question onto the dataset's vocabulary. Measures, dimensions
   and synonyms come from [`retail_sales.schema.json`](data/structured/retail_sales.schema.json)
   ("sales" means revenue, "margin" means profit margin).
2. The parser builds a typed **`AnalyticsQuery`**. The operation is one of: aggregate, rank, share,
   trend, period comparison, distinct count or describe.
3. The query is **validated**. Every column must exist and every filter value must appear in the
   data. Unknown names return a clear HTTP 422 error.
4. **Explicit pandas code** runs the query. There is no `eval` and no query string built from user
   text.
5. The result is a table, a one-line summary and a chart. The chat cites it as `[A1]`.

If the parser cannot map a question, Fathom refuses rather than guessing. Ratios such as profit
margin are computed as `sum(profit) / sum(revenue)`, not as an average of per-row ratios.

![Analytics page answering "What is the profit margin by channel?" with the calculation, a table and a chart](docs/images/ui-analytics.png)

---

## 💻 Tour of the UI

**Chat.** On the left are the V1/V2 switch, the retrieval strategy
(auto/hybrid/semantic/keyword/graph), the reranker and planner toggles, top-k and a document
filter. Example questions are generated from the data.

![Chat page with example questions](docs/images/ui-chat-home.png)

Each answer has badges for the route, the generation mode, faithfulness and completeness. Below it
are expandable sections: citations with the claims each one supports, a claim-by-claim check, the
retrieved passages with their scores, and **How this answer was produced**:

![The "How this answer was produced" panel: sources cited and not cited, tool calls, pipeline steps and timings](docs/images/ui-chat-trace.png)

Questions about numbers are routed to the analytics engine in the same chat:

![Chat answering "Which region has the highest total revenue?" with an analytics table and chart](docs/images/ui-chat-analytics.png)

**Documents.** Upload PDF, TXT or Markdown files with an optional category and tags. You can list
the knowledge base, look at the chunks of a document, delete it or re-index it.

![Documents page with the upload form and the list of 29 indexed documents](docs/images/ui-documents.png)

**Evaluation.** Run the labelled evaluation suite from the browser and browse earlier runs:

![Evaluation page with the run form and retrieval metrics of a previous run](docs/images/ui-evaluation.png)

---

## 🚀 Quick start

There are three ways to run Fathom. They all give the same app: the API on port 8000 and the UI on
`http://127.0.0.1:8501`. None of them needs an API key or a GPU.

| | Docker | Windows | macOS / Linux |
|---|---|---|---|
| **You need** | Docker | [uv](https://docs.astral.sh/uv/) | [uv](https://docs.astral.sh/uv/) |
| **Set up once** | `docker compose pull` | `setup.ps1` | `./setup.sh` |
| **Start** | `docker compose up` | `run.ps1` | `./run.sh` |
| **Tested in CI on** | Ubuntu | Windows x64 | Ubuntu x64, macOS (Apple Silicon) |

![Deployment: the same repository runs locally on Windows with setup.ps1 and run.ps1, on macOS and Linux with setup.sh and run.sh, or in Docker with three containers; GitHub Actions tests all three and publishes the image to ghcr.io](docs/images/deployment.png)

The local setups install about 2 GB (PyTorch and the two models). The first start downloads the two
models (about 100 MB).

### Option 1: Docker (any OS)

With [Docker](https://docs.docker.com/get-docker/) installed, you do not need Python or uv:

```bash
git clone https://github.com/nitya1213/fathom-rag.git
cd fathom-rag
docker compose pull              # prebuilt image from GitHub Container Registry
docker compose up                # then open http://127.0.0.1:8501
```

Use `docker compose up --build` instead to build the image yourself from the source.

This starts three containers:

| Container | What it runs | Port |
|---|---|---|
| `qdrant` | Qdrant vector database in server mode | 6333 |
| `api` | FastAPI backend | 8000 |
| `frontend` | Streamlit UI | 8501 |

- **Same versions as the local setup.** The image installs CPU-only PyTorch and the same pinned
  `requirements.lock`, without the GPU packages.
- **First start.** The API downloads the two models into a cached volume and indexes the sample
  documents. The UI starts once the API reports healthy, which takes a minute or two.
- **Data is kept.** Runtime data (database, uploads, graph) lives in Docker volumes and survives
  restarts. `docker compose down -v` deletes it.
- **LLM settings** (`LLM_PROVIDER`, `OPENAI_API_KEY`, ...) are read from your shell or a `.env`
  file. An Ollama server on the host is reached at `host.docker.internal:11434`.

The image is published as
[`ghcr.io/nitya1213/fathom-rag`](https://github.com/nitya1213/fathom-rag/pkgs/container/fathom-rag)
for `linux/amd64`. Docker Desktop on Apple Silicon runs it through emulation.

| Tag | Built from |
|---|---|
| `latest` | every push to `main` |
| `2.1.0`, `2.1` | each published release |
| `sha-<commit>` | every build, so you can pin an exact version |

### Option 2: Windows

Windows 10 or 11, in PowerShell:

```powershell
winget install --id astral-sh.uv -e      # once; open a new terminal afterwards
git clone https://github.com/nitya1213/fathom-rag.git
cd fathom-rag
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

### Option 3: macOS / Linux

In a terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once (or: brew install uv); open a new terminal
git clone https://github.com/nitya1213/fathom-rag.git
cd fathom-rag
./setup.sh
./run.sh
```

On an Intel Mac, use Docker: PyTorch 2.5 has no builds for Intel Macs.

### What the scripts do

**Setup** (`setup.ps1` or `setup.sh`):

1. Creates `.venv` with Python 3.11. uv downloads Python if it is missing.
2. Installs CPU-only PyTorch, then every dependency at the exact version pinned in
   `requirements.lock`. On Linux, the lock's CUDA packages (about 3 GB) are skipped because the CPU
   build does not need them.
3. Creates `.env` from `.env.example`.
4. Indexes the sample documents.

**Run** (`run.ps1` or `run.sh`) starts the API and the UI, waits until both answer their health
checks, opens the browser, and stops both on Ctrl+C. The API log is in `logs/api.log`.

| | Windows | macOS / Linux |
|---|---|---|
| Skip indexing the samples | `setup.ps1 -SkipIngest` | `./setup.sh --skip-ingest` |
| API only, no UI | `run.ps1 -ApiOnly` | `./run.sh --api-only` |
| Don't open the browser | `run.ps1 -NoBrowser` | `./run.sh --no-browser` |
| Other ports | `run.ps1 -ApiPort 8100 -UiPort 8600` | `./run.sh --api-port 8100 --ui-port 8600` |

**Check an install.** While the app is running, this makes 15 end-to-end checks and leaves the data
unchanged:

```bash
.venv/bin/python scripts/smoke_test.py            # macOS / Linux
.venv\Scripts\python.exe scripts\smoke_test.py    # Windows
```

### Using your own data

The commands below assume the virtual environment is active: `source .venv/bin/activate` on macOS
or Linux, `.\.venv\Scripts\Activate.ps1` on Windows.

- **Documents.** Put them in a folder with one sub-folder per category, then run
  `python scripts/ingest_documents.py --path my_docs/`. Add `--prune` to also remove indexed
  documents that are no longer in the folder.
- **Dataset.** Point `ANALYTICS_DATASET_PATH` at any tidy CSV. To declare synonyms, units and
  derived measures, put a `{name}.schema.json` file next to it (see
  [`retail_sales.schema.json`](data/structured/retail_sales.schema.json)). Without one, the schema
  is inferred.
- **Several knowledge bases.** `DATA_DIR` chooses where the index is stored, so you can keep
  several side by side.

The sample data is committed. `python scripts/generate_sample_data.py` regenerates the CSV, its
schema and the four PDFs byte for byte, so document and chunk IDs stay stable.

> [!IMPORTANT]
> **Embedded Qdrant allows only one process.** With `QDRANT_URL` unset, vectors live in
> `{DATA_DIR}/qdrant`, and only one process can open them. You have three options:
>
> - run the ingestion and evaluation scripts while the app is stopped;
> - use the matching API endpoints or UI pages while the app runs;
> - point `QDRANT_URL` at a Qdrant server.

### Optional: an LLM

Without an LLM (`LLM_PROVIDER=none`, the default), answers are built **extractively**: Fathom
quotes the best source sentences and cites each one. This is fully grounded, but it cannot
paraphrase or combine facts. To generate answers with an LLM, set these values in `.env` and
restart:

```ini
# Any OpenAI-compatible endpoint (OpenAI, vLLM, LM Studio, gateways...)
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini

# or a local Ollama server (ollama pull llama3.1:8b)
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
```

> [!TIP]
> Keys are read only from the environment or `.env`. They are never written in the code, and
> `.env` is git-ignored.

LLM output still goes through the citation check and the validator. If the LLM call fails, the
extractive generator is used instead. Three features work only when a provider is configured:

- the LLM planner (`use_agent=true`);
- LLM routing (`ROUTER_USE_LLM=true`);
- LLM rewriting of follow-up questions (without an LLM, the previous question is put in front of
  the follow-up).

---

## 🔌 API

FastAPI serves the API. Interactive docs are at `http://127.0.0.1:8000/docs`.

<details>
<summary><b>All 18 endpoints</b></summary>

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status of each component (vector store, DB, models, LLM, graph, dataset) |
| POST | `/documents/upload` | Upload and index one or more files (`multipart/form-data`) |
| GET | `/documents` | List documents and their ingestion status |
| GET | `/documents/{id}` | Metadata; add `?include_chunks=true` for the chunks |
| DELETE | `/documents/{id}` | Remove a document from SQLite, Qdrant and the graph |
| POST | `/documents/reindex` | Re-embed; optionally re-chunk or recreate the collection |
| POST | `/chat` | Ask a question. Returns the answer, citations, contexts, route, query analysis, coverage, quality scores, sources, validation and timings |
| POST | `/chat/stream` | Same, streamed as NDJSON events (`start`, `token`..., `end`) |
| GET/DELETE | `/chat/history` | Read or clear a session's history (`?session_id=`) |
| POST | `/retrieval/search` | Inspect semantic, keyword, hybrid or graph retrieval |
| POST | `/retrieval/graph-search` | Entity linking, multi-hop facts and paths |
| GET | `/retrieval/graph/entities` | The most connected graph entities |
| POST | `/analytics/query` | Analytics query, in natural language or structured |
| GET | `/analytics/dataset` | Dataset schema, size, preview and example questions |
| GET | `/analytics/examples` | Example questions generated from the dataset schema |
| POST | `/evaluation/run` | Run the evaluation suite |
| GET | `/evaluation/questions` | Labelled evaluation questions (`?category=`, `?domain=`) |
| GET | `/evaluation/results` | Previous evaluation runs |

</details>

```powershell
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType application/json `
  -Body '{"question": "How is customer churn rate calculated?", "mode": "v2"}'
```

Errors are returned as `{"error": code, "message": ..., "details": ...}`. Stack traces are logged
but never returned to the client.

---

## 📏 Evaluation

```bash
python scripts/validate_eval_dataset.py   # dataset integrity: counts, IDs, evidence present, analytics reproducible
python scripts/evaluate_rag.py --k 5      # with the API stopped (embedded Qdrant), or POST /evaluation/run
```

The labelled dataset has **80 questions**:

| Category | Questions |
|---|---|
| Factual | 15 |
| Conceptual | 10 |
| Multi-document | 15 |
| Comparison | 10 |
| Summarization | 10 |
| Analytical | 10 |
| Multi-hop | 5 |
| Unanswerable | 5 |

Each question has word-for-word evidence excerpts and the IDs of the relevant documents and
chunks. 14 questions about the dataset have expected values computed by independent pandas code
([`scripts/analytics_reference.py`](scripts/analytics_reference.py)).

Results on the bundled corpus (29 documents, 233 chunks). Answers use the extractive generator:
no LLM and no LLM judge.

| Retrieval (70 questions with document evidence) | Recall@5 | Hit@1 | MRR@5 | Evidence recall@5 |
|---|---|---|---|---|
| Basic vector (V1) | 0.921 | 0.900 | 0.929 | 0.921 |
| Hybrid BM25 + vector (RRF) | 0.957 | 0.886 | 0.933 | 0.960 |
| Hybrid + cross-encoder rerank (V2) | 0.960 | 0.943 | 0.968 | 0.963 |
| Graph + hybrid + rerank | 0.960 | 0.943 | 0.968 | 0.963 |

| Answers (k=5) | Keyword recall | Faithfulness | Completeness | Citation correctness | Unanswerable declined | False refusals | Dataset questions exact |
|---|---|---|---|---|---|---|---|
| V1 basic RAG | 0.718 | 0.986 | 0.773 | 0.960 | 2 / 5 | 3 / 75 | 0 / 5 |
| V2 advanced RAG | 0.819 | 0.986 | 0.985 | 0.961 | 4 / 5 | 1 / 75 | 5 / 5 |

A full re-run on Windows reproduced the V2 numbers (keyword recall 0.819, faithfulness 0.986,
completeness 0.985, citation correctness 0.961). The whole suite of 80 questions × 8
configurations took 83 s on a laptop CPU.

Latency depends on the machine. On that run it was 11 ms for vector search, 2 ms for hybrid
search, and about 0.2 s with reranking.

**What the metrics mean.**

- **Faithfulness** is the share of checkable claims that are supported by the passages they cite.
  It is not calculated for refusals.
- **Completeness** is the share of the parts of multi-part questions (33 questions) that the answer
  covers with cited evidence.
- The two are reported separately because an answer can be fully supported and still cover only
  one side of a comparison.

**What helped most.**

- Reranking improves the top result.
- V2's biggest gains come from three things: the evidence gate, the analytics engine, and
  retrieving each part separately with a coverage check.
- The coverage work alone raised keyword recall from 0.750 to 0.819. It raised comparisons from
  0.867 to 0.950 and summaries from 0.500 to 0.733.

> [!CAUTION]
> **Weak areas and caveats.**
>
> - Retrieving several documents with one query is still the weakest area (recall@5 0.77–0.87).
> - The knowledge graph does not change retrieval results on this corpus.
> - The questions were written for this corpus, and the query-analysis rules were developed
>   against them, so the numbers are optimistic.

The full results are in [`docs/evaluation.md`](docs/evaluation.md): every configuration, k = 1, 3
and 5, results by category and by domain, the failure analysis, and the optional LLM judge with its
limitations.

---

## ✅ Tests

```bash
pytest                          # fast offline suite: hashing embeddings, lexical reranker, mock LLM, in-memory Qdrant
pytest -m slow                  # 7 tests with the real MiniLM embedder and cross-encoder
ruff check . && ruff format --check .
python scripts/smoke_test.py    # 15 end-to-end checks against the running app
```

No test calls a paid API. The LLM providers are tested against `httpx.MockTransport`.

Every push runs these checks on GitHub Actions:

| Job | Runs on | What it checks |
|---|---|---|
| `test` | Windows, Ubuntu, macOS | The real setup script, ruff, the offline suite, then the real launcher (`run.ps1` / `run.sh`) and the smoke test against the running app |
| `docker` | Ubuntu | Builds the image, starts Qdrant + API + UI with `docker compose`, runs the smoke test |
| `Publish image` | Ubuntu | Pushes the image to `ghcr.io/nitya1213/fathom-rag` |

---

## 📚 Code documentation

Every module, class and function has a **Doxygen-style** comment. These include `@file`, `@brief`,
`@param`, `@return` and `@throws`, plus `@par Fields` for models.

Most of these comments are `"""!` docstrings. FastAPI routes and Pydantic models are the
exception: their docstrings are shown at runtime (in the OpenAPI page and in JSON schemas), so
their Doxygen text is in `##` comment blocks instead.

To build the HTML reference:

```bash
winget install --id DimitriVanHeesch.Doxygen -e   # Windows
brew install doxygen                              # macOS
sudo apt install doxygen                          # Debian / Ubuntu

doxygen Doxyfile                                  # writes docs/api/html/index.html (git-ignored)
```

Each release also has the generated reference attached as a zip.

The diagrams in this README are draw.io files in [`docs/diagrams/`](docs/diagrams/). Open them in
[draw.io](https://www.drawio.com/) to edit them. The PNG exports are in
[`docs/images/`](docs/images/).

---

## 📁 Project layout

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
data/             sample_documents/{domain}/, structured CSV + schema, evaluation dataset
tests/            unit, integration and evaluation tests
docs/             architecture, RAG pipeline, advanced features, evaluation, diagrams, images
setup.ps1, run.ps1        Windows setup and launcher
setup.sh, run.sh          macOS / Linux setup and launcher
requirements.lock         every dependency pinned (installed by all setups and the Docker image)
Dockerfile, docker-compose.yml   container image and the three-container stack
.github/workflows/        CI on Windows, Ubuntu and macOS; Docker check; image publishing
Doxyfile                  Doxygen configuration for the code reference
```

Further reading:

- [`docs/architecture.md`](docs/architecture.md): components, data flow, storage, design decisions
- [`docs/rag_pipeline.md`](docs/rag_pipeline.md): Version 1 step by step
- [`docs/advanced_features.md`](docs/advanced_features.md): Version 2 features and their trade-offs
- [`docs/evaluation.md`](docs/evaluation.md): method, results, caveats

---

## 🚧 Limitations

- **Retrieving several documents.** When one document matches a question well, it can fill the
  whole top k and push out a second document that is also needed (recall@5 0.77–0.87 for a single
  query). V2 works around this by searching each part of the question and retrying parts that have
  no evidence. But it only splits a question when the grammar shows the parts: comparisons,
  "X and Y", several questions, or "summarise A and B".
- **Query analysis uses rules.** Compared items, sub-questions and summary topics are found with
  English grammar patterns. Unusual phrasing is treated as a single-part question. Such a question
  gets no completeness score and no retry per part.
- **Graph extraction uses rules.** Entities and relations come from general patterns such as
  "X is derived from Y". Unusual phrasing yields fewer relations, and tables yield noisy ones. On
  the bundled corpus the graph does not improve retrieval.
- **Extractive mode cannot combine or calculate.** Without an LLM, answers are quoted source
  sentences grouped by part. They are faithful, but they cannot:
  - build a comparison table;
  - shorten a long section;
  - decide which quoted fact applies to a case (question Q75 quotes SEV2 and SEV3 response times
    for a SEV1 incident);
  - do arithmetic on facts from the documents.

  The UI labels this mode and lists these limits. The LLM path is tested with a mock LLM only, so
  no LLM results are reported.
- **The validator and the completeness metric compare words.** They check that:
  - each citation points to a real passage;
  - each claim shares enough words with its passage;
  - each number appears in the sources;
  - each part is mentioned by a cited claim.

  They cannot detect a claim that reuses the source's words with a different meaning.
- **Near-miss questions.** V2's gate declines 4 of 5 unanswerable questions. It answers
  "What is the maximum upload size?" with the documented maximum *page* size. V1's cosine gate is
  weaker (2 of 5).
- **Reranking adds latency.** It takes about 0.2 to 0.5 s per query on CPU for 20 candidates.
- **Analytics questions** are mapped onto a fixed set of operations. Anything else is refused
  rather than guessed. Parsing works in English only.
- **Embedded Qdrant** allows one process. Use a Qdrant server for a deployment with several
  processes.
- **No authentication** on the API. It is meant for local or private-network use. CORS is off
  unless `CORS_ORIGINS` is set.

---

## 📄 License

[MIT](LICENSE) © 2026 nitya

<p align="center"><sub>Built by nitya · if Fathom is useful to you, a ⭐ helps others find it.</sub></p>
