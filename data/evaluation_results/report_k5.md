# Evaluation report `abc8b68030d1`

- Created: 2026-11-26T04:42:48+00:00 (duration 140.27 s)
- Dataset: 80 questions (75 answerable; 70 with document evidence; 5 structured-data questions)
- Corpus: 29 documents, 233 chunks
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`; reranker: available; generator: `extractive`; LLM judge: off
- Chunking: 900 chars, overlap 150

## Retrieval (k=5, questions with document evidence)

| Configuration | Precision@5 | Recall@5 | Hit@5 | MRR | Evidence recall@5 | Doc recall@5 | Avg latency (ms) |
|---|---|---|---|---|---|---|---|
| v1_semantic | 0.249 | 0.921 | 0.957 | 0.929 | 0.921 | 0.964 | 17.9 |
| bm25_keyword | 0.266 | 0.971 | 1.000 | 0.921 | 0.971 | 1.000 | 0.6 |
| hybrid_rrf | 0.260 | 0.957 | 0.986 | 0.933 | 0.960 | 0.986 | 1.6 |
| hybrid_rrf_rerank | 0.260 | 0.960 | 1.000 | 0.968 | 0.963 | 0.981 | 354.0 |
| graph_hybrid | 0.251 | 0.936 | 0.971 | 0.886 | 0.938 | 0.979 | 2.9 |
| graph_hybrid_rerank | 0.260 | 0.960 | 1.000 | 0.968 | 0.963 | 0.981 | 357.2 |

### Recall@5 by question category

| Category | v1_semantic | bm25_keyword | hybrid_rrf | hybrid_rrf_rerank | graph_hybrid | graph_hybrid_rerank |
|---|---|---|---|---|---|---|
| analytical (5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| comparison (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conceptual (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| factual (15) | 0.933 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_document (15) | 0.767 | 0.867 | 0.833 | 0.867 | 0.800 | 0.867 |
| multi_hop (5) | 0.800 | 1.000 | 0.900 | 0.833 | 0.700 | 0.833 |
| summarization (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Answer quality

Document-question metrics are averaged over answerable questions with document evidence.

Faithfulness is averaged over answers where it was calculated; completeness and evidence coverage over multi-part and comparison questions (see `docs/evaluation.md`).

| Pipeline | Answer relevance | Keyword recall | Faithfulness | Completeness | Evidence coverage | Citation correctness | Context relevance (chunk) | Unanswerable declined | False refusals | Analytics accuracy | Avg latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1_basic_rag | 0.692 | 0.718 | 0.986 | 0.773 | 0.929 | 0.960 | 0.249 | 0.400 | 0.040 | 0.000 | 219.0 |
| v2_advanced_rag | 0.734 | 0.819 | 0.986 | 0.985 | 0.985 | 0.961 | 0.754 | 0.800 | 0.013 | 1.000 | 819.3 |

### Answer correctness by category

`correct` = keyword recall for document questions (0 if refused), exact match for analytics questions, declined for unanswerable questions.

| Category | v1_basic_rag | v2_advanced_rag |
|---|---|---|
| analytical | 0.350 | 0.875 |
| comparison | 0.833 | 0.950 |
| conceptual | 0.950 | 0.950 |
| factual | 0.800 | 0.867 |
| multi_document | 0.628 | 0.778 |
| multi_hop | 0.350 | 0.517 |
| summarization | 0.575 | 0.733 |
| unanswerable | 0.400 | 0.800 |

### Answer completeness by category (multi-part and comparison questions)

| Category | v1_basic_rag | v2_advanced_rag |
|---|---|---|
| analytical | 1.000 | 1.000 |
| comparison | 0.900 | 1.000 |
| conceptual | 1.000 | 1.000 |
| factual | 0.500 | 1.000 |
| multi_document | 0.727 | 0.955 |
| multi_hop | 0.000 | 1.000 |
| summarization | 0.900 | 1.000 |

Metrics are produced by `scripts/evaluate_rag.py`; see `docs/evaluation.md` for definitions.
