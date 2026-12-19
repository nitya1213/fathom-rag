# Evaluation report `e808b60cd491`

- Created: 2026-11-25T10:24:11+00:00 (duration 80.95 s)
- Dataset: 80 questions (75 answerable; 70 with document evidence; 5 structured-data questions)
- Corpus: 29 documents, 233 chunks
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`; reranker: available; generator: `extractive`; LLM judge: off
- Chunking: 900 chars, overlap 150

## Retrieval (k=3, questions with document evidence)

| Configuration | Precision@3 | Recall@3 | Hit@3 | MRR | Evidence recall@3 | Doc recall@3 | Avg latency (ms) |
|---|---|---|---|---|---|---|---|
| v1_semantic | 0.400 | 0.902 | 0.957 | 0.929 | 0.904 | 0.952 | 29.8 |
| bm25_keyword | 0.414 | 0.917 | 0.971 | 0.914 | 0.920 | 0.979 | 1.0 |
| hybrid_rrf | 0.429 | 0.950 | 0.986 | 0.933 | 0.952 | 0.979 | 4.5 |
| hybrid_rrf_rerank | 0.419 | 0.941 | 0.986 | 0.964 | 0.945 | 0.969 | 531.8 |
| graph_hybrid | 0.391 | 0.888 | 0.943 | 0.879 | 0.888 | 0.945 | 9.4 |
| graph_hybrid_rerank | 0.419 | 0.941 | 0.986 | 0.964 | 0.945 | 0.969 | 534.4 |

### Recall@3 by question category

| Category | v1_semantic | bm25_keyword | hybrid_rrf | hybrid_rrf_rerank | graph_hybrid | graph_hybrid_rerank |
|---|---|---|---|---|---|---|
| analytical (5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| comparison (10) | 0.950 | 1.000 | 1.000 | 1.000 | 0.950 | 1.000 |
| conceptual (10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| factual (15) | 0.933 | 0.933 | 1.000 | 1.000 | 0.933 | 1.000 |
| multi_document (15) | 0.733 | 0.800 | 0.800 | 0.833 | 0.733 | 0.833 |
| multi_hop (5) | 0.733 | 0.833 | 0.900 | 0.667 | 0.533 | 0.667 |
| summarization (10) | 1.000 | 0.900 | 1.000 | 1.000 | 1.000 | 1.000 |

Metrics are produced by `scripts/evaluate_rag.py`; see `docs/evaluation.md` for definitions.
