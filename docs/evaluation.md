# Evaluation

Every number in this document was produced by `scripts/evaluate_rag.py` on the bundled synthetic
corpus. Raw reports are in `data/evaluation_results/`: `report_k5.md` (retrieval and answers),
`report_k3_retrieval.md` and `report_k1_retrieval.md` (retrieval only), plus `latest.json` with
per-question details of the most recent full run.

```bash
python scripts/validate_eval_dataset.py              # check the dataset before evaluating
python scripts/evaluate_rag.py --k 5                  # full run (embedded Qdrant: stop the API first)
python scripts/evaluate_rag.py --k 3 --retrieval-only
python scripts/evaluate_rag.py --limit 5              # quick smoke run
python scripts/evaluate_rag.py --llm-judge            # adds LLM-as-a-judge scores (optional, needs an LLM)
# or: POST /evaluation/run {"k": 5, "categories": ["multi_hop"]}  /  the Evaluation page in the UI
```

## Corpus

29 synthetic documents (25 Markdown/TXT, 4 PDF generated from Markdown sources with PyMuPDF) in four
domains, one sub-folder each; the folder name becomes the document's `category`:

| Domain | Documents | Examples |
|---|---|---|
| `technology` | 8 | Python guide, SQL, database selection, REST API standards, architecture patterns (PDF), cloud, data pipelines, data quality |
| `ai_ml` | 9 | ML fundamentals, classification/regression, evaluation metrics (PDF), NLP, embeddings, LLMs, RAG, vector databases, AI evaluation |
| `business` | 6 | KPI handbook, revenue & profitability (PDF), customer analytics, marketing, A/B testing, reporting |
| `operations` | 6 | process management, operational policies, documentation standards, project planning (PDF), risk management, decision making |

Several documents deliberately reference each other (the database selection guide points to the
SQL and vector database documents; the AI evaluation guide uses the A/B testing guide's rules), so
some questions can only be answered by combining documents. 29 documents produce 233 chunks
(900 characters, 150 overlap) and a graph of 538 entities and 368 edges (101 typed relations).

The structured dataset `data/structured/retail_sales.csv` (11,232 weekly rows, 2025; region,
channel, category, product, customer segment; units, orders, sessions, revenue, cost) is generated
with a fixed seed by `scripts/generate_sample_data.py`, which also writes its schema file and the
PDFs. Regenerating produces byte-identical files, so document IDs and chunk IDs are stable.

## Dataset

`data/evaluation_dataset/eval_questions.json` - exactly 80 questions:

| Category | Count | Example |
|---|---|---|
| factual | 15 | What does the HNSW parameter M control and what is its typical value? |
| conceptual | 10 | What is data leakage in machine learning and why is it dangerous? |
| multi_document | 15 | How is the incremental effect of a marketing campaign measured, and which statistical settings apply to that test? |
| comparison | 10 | How do ETL and ELT differ, and which is the default for new pipelines? |
| summarization | 10 | Summarise the change management policy, including the change freeze. |
| analytical | 10 | 5 calculations from document facts (e.g. a PERT estimate) + 5 questions on the structured dataset |
| multi_hop | 5 | A project risk has a likelihood of 4 and an impact of 4. What level is it, to whom is it escalated, and how often does that body meet? |
| unanswerable | 5 | What is the maximum file upload size allowed by the REST API? |

By domain: technology 20, ai_ml 20, operations 15, business 14, cross-domain 6, structured data 5.
By difficulty: easy 16, medium 36, hard 28.

Each question has an ID, category, domain, difficulty, the question, an expected answer, the
relevant document IDs (resolved through a `documents` manifest: `TECH-04` ->
`technology/rest_api_design_standards.md`), **verbatim evidence excerpts** with the document each
comes from, the relevant chunk IDs, answer keywords and an `answerable` flag. Unanswerable
questions have no documents and an `expected_behavior` that states the assistant must say that
sufficient evidence is unavailable; several are near-misses designed to tempt substitution (upload
size vs the documented page size, 2019 revenue vs the 2025 dataset).

22 questions need evidence from two or more documents and 25 from two or more chunks; for
multi-document and multi-hop questions no single document contains all the evidence.

The 14 structured-data questions in `analytics_questions.json` (5 of which are in the 80) have
expected values computed by `scripts/analytics_reference.py` - plain pandas written independently
of the analytics engine.

**Validation.** `scripts/validate_eval_dataset.py` checks the category counts, unique IDs and
texts, that every referenced document exists, that every evidence excerpt occurs in its document's
extracted text (including PDFs) and in at least one chunk, that multi-source questions really need
several documents, the unanswerable rules, and that the reference values match both the stored
values and the analytics engine (14/14). It runs in the test suite.

**How relevance is labelled at run time.** A chunk is relevant to a question if it belongs to a
relevant document and contains one of that document's evidence excerpts (whitespace, case and
Markdown emphasis are ignored). The stored `relevant_chunk_ids` are for reference; the runner
recomputes labels from the excerpts, so labels survive a change of chunk size.

## Metrics

**Retrieval** (averaged over the 70 answerable questions with document evidence; structured-data
and unanswerable questions have no relevant chunks):

- **Precision@k** - relevant chunks in the top k / k. Most questions have 1-3 relevant chunks, so
  Precision@5 is capped near 0.3 by construction; compare configurations, not absolutes.
- **Recall@k** - relevant chunks in the top k / all relevant chunks.
- **Hit@k** - share of questions with at least one relevant chunk in the top k.
- **MRR** - mean of 1 / rank of the first relevant chunk (0 if none in the top k).
- **Evidence recall@k** - share of a question's evidence excerpts that appear in at least one
  top-k chunk. For multi-document questions this is the share of required facts that were found.
- **Doc recall@k** - share of the relevant documents represented in the top k.
- **Latency** - mean wall-clock retrieval time per query (CPU, Apple Silicon laptop).

**Answers** (end-to-end `ChatService.ask`, no conversation history, nothing persisted):

- **Answer relevance** - cosine similarity (MiniLM) between the answer and the expected answer.
- **Keyword recall** - share of required answer keywords present in the answer.
- **Faithfulness** - the validator's score: share of the answer's checkable claims (sentences, list
  items, table cells) whose content words and numbers are found in the passages they cite; a claim
  under a cited heading inherits the heading's citation. It is **not calculated** (reported as
  `None`, excluded from the average) for refusals and for answers without checkable claims, so a
  refusal never shows as "100% faithful". It measures support, not completeness.
- **Completeness** - for comparison, multi-part and multi-topic questions only (33 questions): the
  share of the question's parts (each compared item, each sub-question) that the answer addresses
  with a cited claim that mentions the part and cites a passage covering it. An answer can be
  fully faithful yet 50% complete (one side of a comparison).
- **Evidence coverage** - for the same questions: the share of parts that had at least one relevant
  retrieved passage *before* generation (cross-encoder score above the gate threshold and a lexical
  mention of the part). Completeness <= coverage means the generator dropped covered evidence.
- **Citation correctness** - share of citations pointing at a chunk of a relevant document.
- **Context relevance (chunk)** - share of passages given to the generator that are relevant chunks.
- **Unanswerable declined** - share of the 5 unanswerable questions answered with the
  insufficient-evidence message. **False refusals** - share of the 75 answerable questions refused.
- **Analytics accuracy** - structured-data questions whose computed value is within 0.01 of the
  reference and, for "which ..." questions, whose answer names the expected label.
- **Correct (per category)** - keyword recall for document questions (0 if refused), analytics
  accuracy for dataset questions, declined for unanswerable ones.

Answer relevance, keyword recall, citation correctness and context relevance are averaged over the 70
document questions; faithfulness over those where it was calculated.

## Configurations

| Name | Retrieval | Reranker | Corresponds to |
|---|---|---|---|
| `v1_semantic` | dense only | no | basic vector retrieval (V1) |
| `bm25_keyword` | BM25 only | no | keyword baseline |
| `hybrid_rrf` | dense + BM25, RRF | no | hybrid |
| `hybrid_rrf_rerank` | dense + BM25, RRF | cross-encoder | hybrid + reranking (V2 default) |
| `graph_hybrid` | graph passages + hybrid, RRF | no | graph retrieval alone |
| `graph_hybrid_rerank` | graph passages + hybrid, RRF | cross-encoder | graph-advanced (V2 graph strategy) |
| `v1_basic_rag` | full V1 pipeline | - | V1 |
| `v2_advanced_rag` | full V2 pipeline (query analysis, routing, tools, per-part coverage check with additional retrieval, analytics, gate) | yes | V2 |

## Results

Setup: 29 documents, 233 chunks, embeddings `sentence-transformers/all-MiniLM-L6-v2`, reranker
`cross-encoder/ms-marco-MiniLM-L-6-v2`, **no LLM** (extractive generator), no LLM judge. Quality
metrics were identical across repeated runs; latencies vary with machine load.

### Retrieval, k = 5

| Configuration | Precision@5 | Recall@5 | Hit@5 | MRR | Evidence recall@5 | Doc recall@5 | Latency (ms) |
|---|---|---|---|---|---|---|---|
| v1_semantic | 0.249 | 0.921 | 0.957 | 0.929 | 0.921 | 0.964 | 24 |
| bm25_keyword | 0.266 | 0.971 | 1.000 | 0.921 | 0.971 | 1.000 | 1 |
| hybrid_rrf | 0.260 | 0.957 | 0.986 | 0.933 | 0.960 | 0.986 | 5 |
| hybrid_rrf_rerank | 0.260 | 0.960 | 1.000 | 0.968 | 0.963 | 0.981 | 531 |
| graph_hybrid | 0.251 | 0.936 | 0.971 | 0.886 | 0.938 | 0.979 | 6 |
| graph_hybrid_rerank | 0.260 | 0.960 | 1.000 | 0.968 | 0.963 | 0.981 | 523 |

### Retrieval, k = 3 and k = 1

| Configuration | P@3 | R@3 | Hit@3 | MRR@3 | P@1 = Hit@1 | R@1 | Evidence recall@1 |
|---|---|---|---|---|---|---|---|
| v1_semantic | 0.400 | 0.902 | 0.957 | 0.929 | 0.900 | 0.738 | 0.736 |
| bm25_keyword | 0.414 | 0.917 | 0.971 | 0.914 | 0.871 | 0.695 | 0.696 |
| hybrid_rrf | 0.429 | 0.950 | 0.986 | 0.933 | 0.886 | 0.724 | 0.725 |
| hybrid_rrf_rerank | 0.419 | 0.941 | 0.986 | 0.964 | 0.943 | 0.774 | 0.779 |
| graph_hybrid | 0.391 | 0.888 | 0.943 | 0.879 | 0.814 | 0.659 | 0.663 |
| graph_hybrid_rerank | 0.419 | 0.941 | 0.986 | 0.964 | 0.943 | 0.774 | 0.779 |

### Recall@5 by question category

| Category (questions) | v1_semantic | bm25 | hybrid | hybrid + rerank | graph | graph + rerank |
|---|---|---|---|---|---|---|
| factual (15) | 0.933 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conceptual (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_document (15) | 0.767 | 0.867 | 0.833 | 0.867 | 0.800 | 0.867 |
| comparison (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| summarization (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| analytical, document-based (5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_hop (5) | 0.800 | 1.000 | 0.900 | 0.833 | 0.700 | 0.833 |

Recall@5 by domain (hybrid + rerank / v1_semantic): technology 1.000 / 1.000, business 1.000 /
0.962, operations 0.964 / 0.964, ai_ml 0.950 / 0.825, cross-domain 0.778 / 0.833.

### Answers, k = 5

Run `abc8b68030d1` (after the completeness work below):

| Pipeline | Answer relevance | Keyword recall | Faithfulness | Completeness | Evidence coverage | Citation correctness | Context relevance | Unanswerable declined | False refusals | Analytics accuracy | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1_basic_rag | 0.692 | 0.718 | 0.986 | 0.773 | 0.929 | 0.960 | 0.249 | 2 / 5 | 3 / 75 | 0 / 5 | 219 |
| v2_advanced_rag | 0.734 | 0.819 | 0.986 | 0.985 | 0.985 | 0.961 | 0.754 | 4 / 5 | 1 / 75 | 5 / 5 | 819 |

Before the query-analysis / coverage changes (run `490dbcc7a74b`, same corpus and models) V2 had
answer relevance 0.715, keyword recall 0.750, faithfulness 0.971 (computed per sentence, with
citation-only fragments such as "[2]" split off as separate sentences), context relevance 0.787 and
2 / 75 false refusals; completeness was not measured.

Answer correctness by category:

| Category | v1_basic_rag | v2_advanced_rag | V2 before |
|---|---|---|---|
| factual | 0.800 | 0.867 | 0.867 |
| conceptual | 0.950 | 0.950 | 0.950 |
| multi_document | 0.628 | 0.778 | 0.683 |
| comparison | 0.833 | 0.950 | 0.867 |
| summarization | 0.575 | 0.733 | 0.500 |
| analytical (5 document + 5 dataset) | 0.350 | 0.875 | 0.850 |
| multi_hop | 0.350 | 0.517 | 0.517 |
| unanswerable | 0.400 | 0.800 | 0.800 |

Completeness by category (questions split into parts; V1 / V2): comparison 0.900 / 1.000,
multi_document 0.727 / 0.955, summarization 0.900 / 1.000, multi_hop 0.000 / 1.000.

By domain (V2 / V1): technology 0.925 / 0.754, operations 0.850 / 0.722, ai_ml 0.763 / 0.633,
business 0.750 / 0.726, cross-domain 0.722 / 0.583, structured data 1.000 / 0.000.

## Interpretation

**Retrieval is strong but not at ceiling.** On a 233-chunk corpus every configuration finds a
relevant chunk in the top 5 for at least 95.7% of questions. Differences appear at the top rank and
on multi-source questions. Reranking gives the clearest gain: Hit@1 rises from 0.886 (hybrid) to
0.943 and MRR@5 from 0.933 to 0.968. Dense retrieval is weakest on the AI/ML questions
(recall@5 0.825 vs 0.950 with hybrid + rerank); BM25 is strongest on recall@5 here
because many questions reuse the documents' terms, but has the lowest Hit@1 among the
non-graph configurations.

**Multi-document and multi-hop questions are the hard part for single-query retrieval.** Recall@5
for multi-document questions is 0.77-0.87 in every retrieval configuration: when one document
matches the question well, it fills most of the top 5 and the second document is pushed out (e.g.
Q74 - five chunks from the risk framework, none from the project guide that says how often the
steering committee meets). The retrieval table measures one query per question, so it does not
show the V2 answer pipeline's per-part retrieval: V2 searches each part of the question, checks
that every part has a relevant passage, and searches again for parts that do not. For Q74 the
part "how often does that body meet" refers back to the previous part, so the retry query borrows
the terms of the sentence that answered it ("escalation to the project steering committee") and
finds "the steering committee ... meets monthly" in the project guide.

**Completeness is where the answer-side changes show.** Before the change, comparison and
multi-part answers were a few top-scoring sentences, often from one side (Q44 answered only for
monoliths, Q52 and Q57 scored 0 keyword recall). Now each compared item and each sub-question gets
its own cited section, parts without evidence are stated explicitly ("The knowledge base does not
contain sufficient information about ..."), and V2 completeness is 0.985 (32.5 of 33). Keyword
recall rose from 0.750 to 0.819; summarization from 0.500 to 0.733; multi-document from 0.683 to
0.778. 13 questions improved and one got worse (Q29, below).

**The graph does not improve retrieval on this corpus.** Graph-plus-hybrid with reranking returned
exactly the same top 5 as hybrid + rerank for all 70 questions. Diagnosis: the graph linked
entities for 52 of 70 questions and added passages outside the hybrid top 20 for 11 of them, but
the cross-encoder never ranked any of those into the top 5. Without reranking, the graph passages
hurt (MRR 0.886 vs 0.933 for hybrid; Hit@1 0.814 vs 0.886). The graph's contribution in V2 is the
cited relationship facts and paths it adds to answers, which these metrics do not measure.

**V2's biggest measurable gains are declining unanswerable questions and the structured data.**
V2 declines 4 of 5 unanswerable questions vs 2 of 5 for V1, with fewer false refusals (2 vs 3 of
75), and answers all 5 dataset questions exactly; V1 has no analytics path, so it refuses or quotes
unrelated document sentences for them. The cross-encoder gate is what separates answerable from
unanswerable questions: the best reranked passage scored at least 1.46 for every answerable
question, and -10.84, -10.18, -5.33 and -0.86 for four unanswerable ones. V1's cosine gate cannot
separate them: unanswerable questions scored 0.27-0.55, answerable ones as low as 0.31.

**Context relevance triples in V2** (0.754 vs 0.249) because passages below the rerank threshold are
dropped before generation. It is lower than before (0.787) because the context now also keeps
the best passage for every part of the question, which is sometimes not a labelled-relevant chunk.

**Where V2 is worse or still wrong** (from the per-question results):

- *Q79 (unanswerable, answered).* "What is the maximum file upload size allowed by the REST API?"
  scores 3.90 against the paragraph defining the maximum *page* size, and V2 answers with the page
  size - the substitution this question was written to catch. A threshold cannot fix it without
  refusing answerable questions (the lowest answerable score is 1.46); it needs an entailment check
  or an LLM that can notice the mismatch.
- *Q29 (worse: 1.00 -> 0.67).* "... and which statistical settings apply to that test?" The
  passage with "a significance level (alpha) of 0.05 and a statistical power of 0.8" is retrieved,
  but in the sectioned extractive answer the cross-encoder ranks the p-value definition above it,
  so "0.8" is missing. A sentence-selection limit of extractive mode, not a retrieval miss.
- *Q30 (was a false refusal, now 0.50).* Comparing two AI system versions with users; the A/B
  testing guide is still not retrieved for the whole question, but the part-level search now
  produces a partial answer instead of a refusal.
- *Q35 (completeness 0.5).* One part is covered by retrieval but the extractive answer cites
  sentences that do not mention it.
- *Q74 (multi-hop).* Now answered completely, but the extractive sections place the facts
  awkwardly (the "score of 16" sentence appears under the escalation heading).
- *Q73 (false refusal).* A worked lifetime-value calculation. In an earlier run of this evaluation,
  the dataset parser read "an ARPU of 50 **per month**" as "group by month" and answered with the
  dataset's monthly margin trend (scored 0.5 keyword recall despite being wrong). That bug was fixed
  (a number followed by "per month" is a rate, not a grouping) and the question now goes to document
  search, where V2 declines it (and the extractive generator could not do the arithmetic anyway). This lowers
  V2's multi-hop score from 0.617 to 0.517 and is the more honest behaviour.
- *Summarization (now 0.733 vs V1 0.575).* Summaries with named topics get one section per topic
  and single-topic summaries retrieve more passages (top-k 8-10). Q57 and Q58 still score 0.5:
  the extractive summary lists the most relevant sentences rather than condensing whole sections.
- *Document-based calculations* (PERT estimate, margin of safety, F1 from precision and recall):
  the extractive generator can quote the formula but not compute the result, so these score 0.5-0.7
  keyword recall in both versions.

## Optional LLM judge and its limitations

`--llm-judge` (or `"llm_judge": true` in the API) asks the configured LLM to grade each answered
document question for relevance and faithfulness (0-5, normalised to 0-1) given the question, the
top passages and the answer. It is **off by default**, needs `LLM_PROVIDER` to be configured, and
**no judge results are reported here because no LLM was configured**. If you use it:

- Judge scores depend on the judge model, its version and the prompt; they are not comparable
  across models and drift when a hosted model is updated.
- LLM judges favour longer, fluent answers and answers in their own style, and can be swayed by
  confident wording; they also share the generator's blind spots when the same model is used for
  both.
- The judge sees only the top 5 passages truncated to 600 characters, so it can mark a correct
  answer as unsupported when the evidence was elsewhere.
- It costs one API call per answered question and is not deterministic even at temperature 0.
- Treat it as a second opinion next to the deterministic metrics, and spot-check disagreements by
  hand; it is not a substitute for human review.

## Caveats

- **Synthetic corpus written alongside the questions.** 29 short, clean documents; results say
  little about large or messy real-world collections (scanned PDFs, tables, duplicates).
- **Development and test overlap.** The questions were written for this corpus, and the Q73 parser
  bug was found and fixed with this evaluation. The query-analysis patterns and the coverage
  heuristics were developed while inspecting answers to these questions (e.g. Q41, Q44, Q52, Q74,
  Q75), so the completeness and category gains are optimistic; the analysis rules are generic
  (grammar patterns, no domain terms or document names), but a held-out set would be needed for an
  unbiased estimate.
- **Completeness is lexical too.** A part counts as addressed when a cited claim mentions it (or
  sits under a heading that does) and cites a passage that covers it. It cannot tell whether the
  quoted sentence actually answers the part (Q75 quotes SEV2/SEV3 response times for a SEV1
  scenario and still counts as complete), and it is only defined for questions that split into
  parts.
- **Lexical metrics.** Faithfulness and keyword recall are lexical; answer relevance is embedding
  similarity. They are cheap and reproducible but do not judge meaning - e.g. an answer quoting the
  right formula without computing the result gets partial keyword credit.
- **Extractive generator.** All answer metrics were measured without an LLM. High faithfulness is
  largely a property of quoting sources, not evidence that an LLM configuration would be equally
  faithful.
- **Small counts.** With 5 unanswerable questions, one question moves "declined" by 20 points; with
  75 answerable questions, one false refusal moves the rate by 1.3 points.
