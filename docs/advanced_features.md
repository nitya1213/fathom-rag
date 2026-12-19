# Version 2 - Advanced features

Version 2 (`mode="v2"`, the default) keeps the V1 pipeline's ingestion, prompts, citations and
validator and adds the features below. Each section covers what it does, why, the trade-offs, where
the code lives and how it is tested.

```
question -> query analysis (answer type, structure, parts) -> router
         -> tool plan (deterministic or LLM) -> evidence per step
         -> per-part coverage check -> additional retrieval for uncovered parts
         -> coverage-aware context selection -> evidence gate
         -> structured generation (table / sections) -> claim validation
         -> answer + faithfulness + completeness + trace
```

---

## Hybrid retrieval with Reciprocal Rank Fusion

**What.** Dense retrieval (Qdrant) and BM25 keyword retrieval each return `RETRIEVAL_CANDIDATE_K`
(20) candidates; they are merged with RRF:

\[ \text{rrf}(d) = \sum_{l \in \text{lists}} \frac{1}{k + \text{rank}_l(d)}, \quad k = 60 \]

**Why.** Dense retrieval handles paraphrases ("what happens when a client sends too many requests?"
finds the rate-limiting rule); BM25 handles exact identifiers and rare terms that embeddings blur
(`DQ-004`, `HNSW`, `ef_search`, "PERT"). RRF uses ranks, not scores, so unbounded BM25 scores and
cosine similarities need no fragile normalisation, and a chunk ranked well by both beats one ranked
first by only one.

**Details.** BM25 (`app/retrieval/keyword_retriever.py`) uses `rank_bm25` with a Lucene-style IDF
(`log(1 + (N - n + 0.5) / (n + 0.5))`): the library's default Okapi IDF goes negative for terms in
more than half of the documents, which in a small corpus made common-but-relevant terms *penalise*
a chunk. Tokenisation keeps identifiers intact and folds plurals. The index is built in memory from
SQLite and rebuilt when the corpus fingerprint changes. Each fused result keeps its per-retriever
scores and ranks (`scores.vector`, `scores.bm25`, `scores.rrf`, ...), which the UI displays.

**Trade-off.** Two retrievals per query (BM25 is ~1 ms here). In-memory BM25 suits small and medium
corpora; at scale it would move to Qdrant sparse vectors or OpenSearch behind the same interface.

**Code / tests.** `hybrid_retriever.py`, `keyword_retriever.py`;
`tests/unit/test_retrieval_components.py` (RRF arithmetic, identifier lookup, filters, index
refresh).

## Cross-encoder reranking

**What.** The fused candidates are re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2`, which reads
query and passage together and outputs a relevance logit; the top `k` are kept.

**Why.** A bi-encoder embeds query and passage independently and cannot model their interaction; a
cross-encoder can, but is too slow to run over the whole corpus. Retrieve-then-rerank gets most of
the accuracy at bounded cost. On the evaluation set, reranking moves Hit@1 from 0.886 (hybrid) to
0.943 and MRR@5 from 0.933 to 0.968.

**Trade-off.** About 0.5 s per query on CPU for 20 candidates (520-560 ms across evaluation runs),
versus ~5 ms for hybrid retrieval alone. It is optional per request (`use_reranker`) and globally (`RERANKER_ENABLED`). If
the model cannot be loaded, retrieval continues without it and responses report
`reranker: unavailable`.

**Code / tests.** `app/retrieval/reranker.py`; the deterministic `LexicalOverlapReranker` stands in
for it in offline tests; `tests/integration/test_real_models.py` (`pytest -m slow`) uses the real
model.

## Evidence gate (V2)

When candidates are reranked, the gate uses the best cross-encoder logit instead of cosine
similarity: answer only if it is at least `MIN_RERANK_SCORE` (0.0, roughly a 50% relevance estimate
for this model). Passages below the threshold are also removed from the context before generation
(keeping at least one), so the generator does not quote marginal passages.

Measured on the evaluation set: every answerable question's best reranked passage scores at least
1.46; four of the five unanswerable questions score -10.84, -10.18, -5.33 and -0.86. That
separation is why V2 declines 4 of 5 unanswerable questions where V1's cosine gate declines 2
(cosine scores of unanswerable questions, 0.27-0.55, overlap answerable ones, which go as low as
0.31). The fifth ("What is the maximum file upload size allowed by the REST API?") scores 3.90
against the paragraph on maximum *page* size and is answered with it - a known miss that a
threshold cannot fix.

Without reranking, the gate accepts evidence if the best cosine is at least `MIN_VECTOR_SCORE`
(0.30) or BM25/graph results cover at least a third of the query terms.

## Query routing

**What.** `QueryRouter` (`app/agents/query_router.py`) classifies each question into a route with a
confidence and a human-readable reason:

| Route | Typical trigger | Execution |
|---|---|---|
| `unsupported` | empty questions, greetings and small talk, prompt-injection phrasing | scoped refusal, no retrieval |
| `analytics` | a dataset measure plus an anchor to the data (dimension value, "by region", a period in range) | analytics engine only |
| `analytics_and_documents` | numbers *and* a policy/definition cue | analytics + document search |
| `multi_document` | "compare", "difference", several questions in one | decomposition, search per part, passage comparison |
| `graph` | "related", "depends on", "feeds into", "lineage" | graph traversal + graph-fused retrieval |
| `keyword` | identifiers (`DQ-004`, `snake_case`, quoted phrases) | BM25 |
| `semantic` | conceptual "why/explain/how does" questions | dense retrieval |
| `hybrid` | anything else (confidence 0.55) | hybrid retrieval |

**Why rules.** Routing runs on every request, so it must be fast, free, deterministic and
testable. The LLM router is used only if `ROUTER_USE_LLM=true`, an LLM is configured, *and* the rule
confidence is below 0.6 (i.e. the question fell through to the default). An invalid LLM label keeps
the rule decision. Questions like "How many story points should a sprint contain?" or "How is gross
margin calculated?" contain analytics-like words but are document questions; without an anchor to
the dataset they go to document search. The dataset cue comes from the analytics parser, which
builds it from the schema, so the router itself holds no domain vocabulary; the LLM router prompt
is given a one-line description of the dataset generated from the schema.

**Trade-off.** The generic cues (comparison words, relationship verbs, identifier shapes) are
English-only and miss unusual phrasings; the LLM router covers low-confidence cases. Users can
override routing with `strategy`.

**Code / tests.** `tests/unit/test_routing_and_reasoning.py` (parametrised route table, policy
questions with numeric wording, LLM routing only below the confidence threshold, invalid-JSON
fallback).

## Knowledge graph / GraphRAG

**Construction** (`app/graph/entity_extractor.py`, `graph_builder.py`). At ingestion each document
is scanned by a rule-based extractor:

- *Entities*: headings, bold/backticked terms, acronym definitions ("Key Performance Indicator
  (KPI)" creates an alias), Title Case phrases, rule IDs (`DQ-004`), snake_case table names, and noun
  phrases around relation verbs. Normalisation folds plurals, determiners and aliases into one node.
- *Relations*: 46 verb phrases mapped to 36 relation types (`calculated_using`, `derived_from`,
  `feeds_into`, `depends_on`, `owned_by`, `measures`, ...), e.g. *"The expected lifetime is derived
  from the churn rate"* becomes `expected lifetime -derived_from-> churn rate`.
- *Co-occurrence*: entities in the same sentence get a weak `co_occurs_with` edge.
- *Provenance*: every node and edge records the documents and chunk IDs it came from, so deleting a
  document removes exactly its contribution.

The sample corpus (29 documents) produces 538 entities and 368 edges, 101 of which are explicit
typed relations.
The graph is a NetworkX `MultiDiGraph` persisted as JSON (`NetworkXGraphStore`); a Neo4j
implementation would provide the same methods with Cypher.

**Retrieval** (`app/graph/graph_retriever.py`):

1. *Entity linking* - query n-grams matched to node keys and aliases.
2. *Multi-hop traversal* - breadth-first up to `GRAPH_MAX_HOPS` (2) on the undirected view. Fact
   weight = relation strength x (1 + 0.2 x supporting documents, capped at 5) / hop distance;
   co-occurrence edges have strength 0.25.
3. *Path explanation* - for every pair of linked entities, up to three shortest paths are found,
   preferring paths over explicit relations to co-occurrence shortcuts. Bridging facts get a 1.5x
   weight because they directly answer "how is X related to Y".
4. *Grounding* - chunks are scored by the weights of the facts extracted from them and returned as
   ordinary citable passages; the `graph` strategy fuses them with hybrid results via RRF.

In answers, a connecting path is rendered as one sentence ("Knowledge-graph connection: A feeds
into B, and B is used to calculate C. [2][4]") only if every fact on it can be cited to a passage
in the context.

**Trade-off.** Rule extraction works best on definitional prose and misses relations phrased
unusually. It is also noisy on tables and trailing phrases: in this corpus it extracts, for
example, `expected lifetime -derived_from-> as explained` next to the correct relation, and
relations between table-cell fragments. These noisy edges are one reason graph passages do not
improve retrieval here (see [evaluation.md](evaluation.md)). An LLM extractor could implement the same `ExtractionResult` contract at higher
ingestion cost.

**Code / tests.** `tests/unit/test_graph.py` (extraction, aliasing, persistence, document removal,
multi-hop path between entities two hops apart).

## Query analysis and answer structure

`app/agents/query_analysis.py` decides, deterministically and from grammar only (no domain terms,
document names or LLM), what a complete answer must contain:

| Answer type | Detected from | Structure | Parts that need evidence |
|---|---|---|---|
| comparison | "compare A and B", "difference between", "how do A and B differ", "A vs B", "better than", "A or B?" choices, enumerations of 3+ items | table | each item; dimensions from "in terms of ..." or the defaults *what it is / strengths / limitations / when to use it* |
| summarization | "summarise", "overview of", "outline" ... | sections | each named topic ("rate limiting and versioning"); single-topic summaries retrieve more passages (top-k 8-10) |
| multi_part | several questions / wh-clauses | bullets per part | each part; a leading scenario ("An API returns 503 errors.") is kept as a premise for every part's query |
| relationship / explanation / factual | "how is X related to Y", "why ..." / otherwise | direct | the question as a whole |

Follow-on parts that refer back ("how often does *that body* meet?", "the action taken for
*each*") borrow the previous part's terms. A shared head noun is distributed ("HNSW and IVF
indexes" -> "HNSW indexes", "IVF indexes"). "instead of" / "or" count as a choice only at the start
of a choice question, so "what does X do instead of publishing ..." stays a single question.

## Context sufficiency per part (`app/retrieval/coverage.py`)

The evidence gate asks "is anything relevant?"; the coverage check asks "is **every part**
covered?". A part is covered by a passage that (1) scores at least the gate threshold with the
cross-encoder against the part's query or its bare label ("tuple" is a clearer query than "What is
tuple?") - or, without a reranker, passes the keyword-coverage threshold - and (2) mentions the
part lexically (a compared item by name; a question part by one of its terms, word-form variants
allowed), so a passage about one side of a comparison cannot count for the other.

For each uncovered part (at most 3) V2 runs **one additional retrieval** with a wider candidate
pool (40): the bare item name for a compared item, the part query otherwise. A part that refers
back to the previous part is searched with the terms of the sentence that answered it (Q74:
"to whom is it escalated" -> "... escalation to the project steering committee" -> the retry for
"how often does that body meet" finds the steering committee's meeting frequency in another
document). Context selection then takes the best passage of every covered part round-robin, then
the best passages for the whole question, within a budget of max(top-k, 2 x parts + 2) <= 10.

Parts still without evidence are **stated** in the answer ("The knowledge base does not contain
sufficient information about GraphQL APIs.") instead of being silently dropped; the question is
refused only when no part is covered. A long multi-part question rarely scores well against any
single passage, so when parts are covered the per-part check overrides the whole-question gate.

## Structured, cited answers

- **LLM mode** - the prompt adds answer guidance built from the analysis and coverage: for
  comparisons a Markdown table `| Aspect | A | B |` with one row per dimension, a citation in every
  cell and "Not stated in the sources" for empty cells, followed by key-difference bullets; one
  `###` section per summary topic; one bold heading per question part; an evidence map (which
  passages cover which part) and the list of parts with no evidence, which the answer must name.
  This path is tested with a mock LLM (prompt content, per-cell validation); no LLM output quality
  is reported.
- **Extractive mode** - one bold section per compared item / part / summary topic, each bullet a
  quoted, cited source sentence; a "Key differences" section from sentences that mention two or
  more items; table rows in the sources are rewritten as sentences ("tuple (type) - Mutable: No;
  ..."); parts pick sentences round-robin so a later part's best sentence is not used up by an
  earlier section; sentences that start with a pronoun are only quoted right after their antecedent.
  The response labels the mode (`generation.mode = "extractive"`) with its limitations, and the UI
  shows them.

## Faithfulness vs completeness

| | Faithfulness | Completeness |
|---|---|---|
| Question | Is every claim supported by the passage it cites? | Does the answer address every part of the question? |
| Unit | claim: sentence, list item or table cell (a claim under a cited heading inherits the citation) | question part (compared item, sub-question, topic) |
| Calculated | when the answer has checkable claims; `None` for refusals - never shown as 100% | for comparison / multi-part / multi-topic questions |
| Method | content-word overlap + numeric grounding against the cited passages | a cited claim (or its heading) mentions the part and cites a passage that covers it |

Both are returned in `quality` with a plain-language explanation and basis ("5 of 5 checked claims
supported"), plus `evidence_coverage` (parts with a relevant passage before generation). Each
citation lists the claims it supports.

## Multi-step reasoning

Complex questions are decomposed into sub-questions (`app/agents/reasoning.py`): the query
analysis above provides the parts; otherwise, with an LLM, a decomposition prompt is tried;
without one the question stays whole.

Each sub-question gets its own retrieval (the whole question is searched first), and every part
goes through the coverage check above. The user sees the sub-questions and whether evidence was found for each - **not** a
hidden chain of thought. Mixed questions combine both kinds of evidence: the numerical clause goes
to the analytics engine and the rest to document search.

## Controlled agent and tools

`ToolRegistry` (`app/agents/tools.py`) exposes six tools, each with a Pydantic argument schema:

| Tool | Purpose |
|---|---|
| `search_documents` | retrieval with any strategy (respects request filters and reranker setting) |
| `search_knowledge_graph` | entity linking and multi-hop facts |
| `get_document_metadata` | list indexed documents |
| `compare_passages` | shared/unique terms and numbers across chunks |
| `run_analytics` | validated analytics query (natural language or structured) |
| `get_dataset_info` | dataset schema and coverage |

Arguments are validated before execution; invalid arguments, unknown tools and tool exceptions
become `ok=false` results instead of crashing. There is no shell, SQL or code-execution tool.

`AgentOrchestrator` has two planners producing the same `AgentRun` (evidence + trace):

- **Deterministic planner** (default): a fixed tool plan per route.
- **LLM planner** (`use_agent=true`, needs an LLM): a JSON tool-calling loop capped at
  `AGENT_MAX_STEPS` (6). Repeated identical calls end the loop; two malformed responses end it; if
  it gathers no evidence or fails, the deterministic plan runs instead.

The agent never writes the answer. Its evidence goes through the same gate, generator and validator
as every other path, and its tool trace (tool, arguments, summary, duration) is returned.

**Code / tests.** `tests/integration/test_agent_tools.py` (tool whitelist, schema validation,
unknown tools, exception isolation, filter inheritance, step cap, repeated-call guard) and
`tests/integration/test_rag_flow.py` (scripted LLM planner end to end, planner failure fallback).

## Structured analytics

**What.** Numerical questions about the structured dataset are answered by `AnalyticsEngine`
(`app/analytics/engine.py`). Nothing in the engine or parser names a column: everything comes from
the dataset schema (`app/analytics/schema.py`):

- **Schema file.** `retail_sales.schema.json` next to `retail_sales.csv` declares the date column
  and granularity, the dimensions (with synonyms, e.g. `customer_segment` = "segment"), the measures
  (with units and synonyms) and derived measures: a `difference` (`profit = revenue - cost`) or a
  `ratio` (`profit_margin = profit / revenue`, `conversion_rate = orders / sessions`,
  `average_order_value = revenue / orders`). Ratios are always computed as a ratio of sums per
  group, never as an average of row ratios.
- **Inference.** Without a schema file, the date column (a datetime column, a column named like
  "date", or a text column whose values parse as ISO dates), numeric measures and low-cardinality
  text dimensions are inferred, so any tidy CSV works (`tests/unit/test_analytics.py` runs the
  engine on an unrelated support-ticket CSV with no schema).
- **Operations.** `aggregate` (sum/mean/median/max/min, optionally per week/month/quarter/year
  first), `rank` (top/bottom N groups), `share` (of the total), `trend` (by week/month/quarter/year),
  `compare_periods` (two periods, absolute and % change), `count_distinct` and `describe`. Filters
  are dimension -> values; values are checked against the data.
- **Parser.** `AnalyticsQueryParser` builds its vocabulary from the schema (measure and dimension
  names, labels, synonyms) and from the distinct values of each dimension ("West", "Online",
  "Enterprise"), and understands periods (months, quarters, halves, years, ISO dates; a bare
  month defaults to the dataset's year). A question counts as a dataset question only if it names a
  measure *and* something that anchors it to the data: a dimension value, a grouping ("by region",
  "which channel"), a period inside the dataset's range, or a reference to the dataset. That is what
  keeps "How is gross margin calculated?", "What revenue did the company report in fiscal 2019?" and
  "A plan earns 50 per month..." in document search.
- **Execution** is explicit pandas code - no `eval`, no generated SQL or code - and returns a
  summary, the calculation (e.g. `sum(profit) / sum(revenue) grouped by channel; 11,232 rows`),
  the filters, rows used, a table and a chart specification.

Example: "Which region has the highest total revenue?" -> *West has the highest total revenue with
11,954,271.07, followed by North (10,879,227.71).* `[A1]`

**Why.** LLMs are unreliable at arithmetic over tables and their numbers cannot be audited. Here
every number is computed, the calculation is shown, and the result enters the answer as `[A1]`
evidence; the validator flags any answer number that is not in the evidence.

**Trade-off.** Questions outside the supported operations raise a clear error (and the chat falls
back to document search) instead of being guessed. An LLM could produce `AnalyticsQuery` JSON for
harder phrasings while keeping execution deterministic; this is not implemented.

**Code / tests.** `tests/unit/test_analytics.py` checks all 14 reference questions
(`data/evaluation_dataset/analytics_questions.json`) against `scripts/analytics_reference.py`
(independent pandas), ratio-of-sums semantics, per-period averages, trend ordering, query
validation, unknown measures/filters/empty ranges, document questions that must not be treated as
dataset questions, schema inference and an unrelated dataset.

## Hallucination controls (summary)

| Control | Where |
|---|---|
| Evidence gate before generation (cosine or cross-encoder) | `retrieval/evidence.py` |
| Context filter dropping low-relevance reranked passages | `EvidenceGate.filter_context` |
| Grounded system prompt with exact refusal sentence | `generation/prompts.py` |
| Citation sanitising (markers must point at provided passages) | `AnswerValidator.sanitize` |
| Claim support (sentences, list items, table cells) + numeric grounding, rejection of unsupported answers | `AnswerValidator.validate` |
| Per-part coverage check, additional retrieval, explicit "not covered" statements | `retrieval/coverage.py`, `ChatService._ensure_coverage` |
| Numbers from validated pandas operations only | `analytics/engine.py` |
| Extractive fallback when the LLM fails | `AnswerGenerator.generate` |
| Scoped refusal for small talk and injection-style prompts (other off-topic questions are declined by the evidence gate) | `QueryRouter` |
| Follow-up rewrites rejected if they look like refusals or contain citations | `ChatService._contextualize` |
