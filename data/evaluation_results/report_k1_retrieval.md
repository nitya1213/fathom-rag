# Evaluation report `ded5f5a087d6`

- Created: 2026-11-25T10:31:12+00:00 (duration 80.82 s)
- Dataset: 80 questions (75 answerable; 70 with document evidence; 5 structured-data questions)
- Corpus: 29 documents, 233 chunks
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`; reranker: available; generator: `extractive`; LLM judge: off
- Chunking: 900 chars, overlap 150

## Retrieval (k=1, questions with document evidence)

| Configuration | Precision@1 | Recall@1 | Hit@1 | MRR | Evidence recall@1 | Doc recall@1 | Avg latency (ms) |
|---|---|---|---|---|---|---|---|
| v1_semantic | 0.900 | 0.738 | 0.900 | 0.900 | 0.736 | 0.824 | 17.2 |
| bm25_keyword | 0.871 | 0.695 | 0.871 | 0.871 | 0.696 | 0.824 | 1.5 |
| hybrid_rrf | 0.886 | 0.724 | 0.886 | 0.886 | 0.725 | 0.824 | 7.5 |
| hybrid_rrf_rerank | 0.943 | 0.774 | 0.943 | 0.943 | 0.779 | 0.838 | 523.7 |
| graph_hybrid | 0.814 | 0.659 | 0.814 | 0.814 | 0.663 | 0.817 | 7.2 |
| graph_hybrid_rerank | 0.943 | 0.774 | 0.943 | 0.943 | 0.779 | 0.838 | 544.8 |

### Recall@1 by question category

| Category | v1_semantic | bm25_keyword | hybrid_rrf | hybrid_rrf_rerank | graph_hybrid | graph_hybrid_rerank |
|---|---|---|---|---|---|---|
| analytical (5) | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| comparison (10) | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| conceptual (10) | 1.000 | 1.000 | 1.000 | 1.000 | 0.800 | 1.000 |
| factual (15) | 0.867 | 0.867 | 0.867 | 1.000 | 0.800 | 1.000 |
| multi_document (15) | 0.433 | 0.500 | 0.433 | 0.467 | 0.400 | 0.467 |
| multi_hop (5) | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 |
| summarization (10) | 0.700 | 0.300 | 0.600 | 0.700 | 0.500 | 0.700 |

Metrics are produced by `scripts/evaluate_rag.py`; see `docs/evaluation.md` for definitions.
