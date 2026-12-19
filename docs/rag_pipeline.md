# Version 1 - Foundational RAG pipeline

Version 1 (`mode="v1"`) is the baseline every advanced feature is measured against:

```
question -> follow-up rewrite -> query embedding -> Qdrant top-k (cosine)
         -> evidence gate -> prompt with numbered passages -> generation
         -> citation sanitising -> validation -> answer + citations
```

Entry point: `ChatService._prepare_v1` and `ChatService._generate` in
`app/services/chat_service.py`.

## 1. Documents in, chunks out

See [architecture.md](architecture.md#ingestion-apingestionpipelinepy) for the ingestion steps. The
choices that matter for answer quality:

- **Structure-aware chunking** (`app/ingestion/chunker.py`). Chunks follow headings and paragraphs
  instead of fixed windows, so a chunk is usually one coherent idea and its `section` metadata
  (e.g. `REST API Design Standards > Rate Limiting`) is meaningful in citations.
- **Size 900 characters, overlap 150** (configurable). At this size a section of the sample
  documents typically fits in one or two chunks (29 documents -> 233 chunks); overlap is whole trailing sentences so facts that
  straddle a boundary remain retrievable.
- **Searchable text** = section path + chunk text. Headings carry topic words that the paragraph
  itself often omits ("Rate Limiting" heading over "Each API key may make up to 1,000 requests...").
- **PDF headings** are recovered from the extracted text (short Title-case lines followed by text),
  so PDF chunks carry section paths like Markdown ones.
- **Metadata** stored with every chunk: document ID/name/type, page number (PDF), section, chunk
  index, category, tags, character count. Used for citations and filtering.

## 2. Embeddings

`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalised, cosine). It is small enough
to run on CPU in milliseconds per query and is a standard retrieval baseline. `EmbeddingService`
batches document embedding and caches by text hash. At startup the vector store compares the model's
dimension with the existing Qdrant collection, so switching models without re-indexing fails loudly
(with the `rebuild_index.py --recreate` command in the error) instead of returning garbage.

`HashingEmbeddingProvider` is a deterministic, dependency-free substitute used by the offline tests.

## 3. Retrieval

`VectorRetriever` embeds the query and asks Qdrant for the `top_k` (default 5) most similar chunks,
optionally filtered by document IDs or categories (Qdrant payload filters, so filtering happens
inside the search rather than after it). Each result keeps its cosine score in `scores["vector"]`.

## 4. Conversation history

The last `HISTORY_TURNS` (4) exchanges of the session are loaded from SQLite.

- **Follow-up rewriting**: if the question looks like a follow-up (pronouns such as "it/that/
  those", or starts with "and/what about") and is short, it is turned into a standalone retrieval
  query. With an LLM, the LLM rewrites it; the rewrite is discarded if it is too long, too short,
  a refusal or contains citation markers. Without an LLM, the previous user question is prepended.
- **Generation**: history messages are included in the LLM prompt (truncated to 1,500 characters
  each) so the answer can refer back, but retrieval always uses the standalone query.

## 5. Evidence gate (insufficient-evidence handling)

`EvidenceGate.assess` (`app/retrieval/evidence.py`) runs **before** generation. V1 has no reranker,
so it uses the best cosine similarity: if it is below `MIN_VECTOR_SCORE` (0.30) the pipeline
returns *"The knowledge base does not contain sufficient information to answer this question."*
without calling the generator.

This gate is deliberately simple and is V1's main weakness: on the evaluation set, unanswerable
questions reach cosine 0.27-0.55 because they share vocabulary with the corpus ("API", "data
engineering team", "revenue"), while some answerable questions score as low as 0.31, so V1
declines only 2 of 5 of them. V2 replaces it with a cross-encoder gate (see
[advanced_features.md](advanced_features.md#evidence-gate-v2)).

## 6. Prompt construction

`app/generation/prompts.py`:

- **System prompt** - answer only from the numbered passages and dataset results; cite every
  factual sentence as `[n]`; never invent numbers, names or thresholds; if the context is
  insufficient reply with the exact refusal sentence.
- **User prompt** - numbered passages with their source label
  (`[2] (rest_api_design_standards.md, section: REST API Design Standards > Rate Limiting)`), then the
  question. V2 adds `[A1]` analytics results and knowledge-graph facts in separate sections.

Passages are numbered in retrieval order and the same numbering is used for citations, so a citation
marker can be resolved mechanically to a chunk.

## 7. Generation

`AnswerGenerator` (`app/generation/answer_generator.py`) has two modes behind one interface:

- **LLM mode** - the configured provider (OpenAI-compatible or Ollama, temperature 0.1) receives the
  prompt. Streaming is supported for both providers. If the call fails, the generator falls back to
  extractive mode and says so in the `notice` field.
- **Extractive mode** (no LLM configured) - the answer is assembled from source sentences:
  1. Split the context passages into clean sentences (headings, FAQ questions, blockquote markers
     and dangling "the following:" intros are removed or merged with their list items).
  2. Score each sentence against the question with the cross-encoder, plus a small prior for
     passages ranked higher by retrieval. The scored text is prefixed with the section heading so
     short sentences keep their topic, and continuation sentences ("The build_facts task
     *therefore* reprocesses...", "If the guardrail is breached...") are scored together with the
     sentence before them.
  3. Keep up to 4 sentences close to the best score, drop near-duplicates, cite each with its
     passage number. A selected continuation sentence brings the sentence it continues with it.
  4. For comparison, multi-part and summary questions, build one cited section per item / part /
     topic and name the parts without evidence (see `docs/advanced_features.md`).

  Extractive answers are faithful by construction but cannot paraphrase or combine facts into a
  new sentence, build a table, or calculate. The response carries `generation.mode =
  "extractive"` with a list of these limitations; the UI shows an "extractive mode" badge and
  how to enable an LLM.

## 8. Citations and validation

1. **Sanitising** - citation markers that do not refer to a provided passage (`[7]` when only 5 were
   given) are removed and reported (`invalid_citations`).
2. **Citations** - `build_citations` returns only passages that are actually cited in the answer,
   with document name, page, section, chunk ID and an excerpt. Nothing is fabricated: a citation is
   always a pointer to a retrieved chunk.
3. **Validation** (`app/generation/validator.py`) - for each claim (a sentence, list item or
   table cell; a citation-only fragment such as "[2]" stays with its sentence, and a claim under a
   cited heading inherits the heading's citation):
   - *support*: share of its content words found in the passages it cites (falls back to all
     passages when uncited or mis-cited);
   - *numeric grounding*: every number must appear somewhere in the evidence.
   Faithfulness is the share of supported claims, reported with its basis ("5 of 5 checked claims
   supported"). It is `None` - "not calculated" - for refusals and answers without checkable
   claims. Uncited claims are counted and reported. The verdict is `supported` (>= 0.8),
   `partially_supported` (>= 0.34) or `unsupported`; unsupported answers are **withheld** and
   replaced by the insufficient-evidence message with an explanation.

The validator is lexical. It catches invented numbers, citations to non-existent passages and
answers about a different topic; it cannot catch a claim that reuses the source's words with a
different meaning.

## 9. Response

`POST /chat` returns the answer plus everything needed to audit it: `contexts` (text, document,
page, section, scores), `citations` (each with the claims it supports), `evidence` (gate decision
and reason), `validation` (verdict, per-claim checks), `quality` (faithfulness and completeness,
each with its basis and an explanation), `analysis` and `coverage` (question parts and the
passages covering them), `sources` (per document: passages, which were cited), `generation` (mode,
label, limitations), `generator` (`extractive`, `openai:<model>`, ...), `timings_ms` and the
session ID. `POST /chat/stream` emits the same data as NDJSON: a `start`
event with the retrieval payload, `token` events, and an `end` event with the validated response.

## Document filtering

Both versions accept `document_ids` and `categories`. Filters are applied inside Qdrant (vector
search), in the BM25 candidate set and in graph retrieval, and the agent's tools inherit them, so a
filtered question can never be answered from an excluded document.
