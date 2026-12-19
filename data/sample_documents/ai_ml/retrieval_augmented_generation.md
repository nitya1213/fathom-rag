# Retrieval Augmented Generation

Retrieval augmented generation (RAG) answers questions by first retrieving relevant passages from a
document collection and then asking a language model to answer using only those passages. RAG lets a
system use private and up-to-date knowledge and cite its sources, without retraining the model.

## Pipeline Stages

A RAG system has an indexing pipeline and a query pipeline. Indexing loads documents, splits them into
chunks, embeds each chunk and stores the vectors with metadata. At query time the system embeds the
question, retrieves candidate chunks, optionally reranks them, builds a prompt from the best chunks and
generates an answer with citations.

## Chunking

Chunk size is a trade-off. Small chunks are precise but can lose the surrounding context; large chunks
keep context but dilute the embedding and waste prompt space. A typical starting point is 500 to 1,000
characters per chunk with an overlap of 10% to 20% between neighbouring chunks, so that sentences on a
boundary appear in both. Chunks should follow the document structure where possible and keep the section
heading as metadata.

## Hybrid Retrieval

Dense vector search matches meaning and handles paraphrases, but it can miss exact identifiers such as
error codes or product names. Keyword search with BM25 matches exact terms but misses synonyms. Hybrid
retrieval runs both searches and merges the two ranked lists. Reciprocal Rank Fusion (RRF) is the usual
merging method: each document receives the sum of 1 / (k + rank) over the lists it appears in, with k = 60.
RRF only uses ranks, so it does not require the scores of the two retrievers to be on the same scale.

## Reranking

The first retrieval stage optimises for recall and returns a broad candidate set, typically the top 20 to
50 chunks. A cross-encoder reranker then scores each candidate together with the question and keeps the
best few, typically 3 to 5, for the prompt. Reranking improves precision at a modest latency cost because
it only scores a short list.

## Grounding, Refusal and Citations

The prompt instructs the model to answer only from the provided context and to cite the passage that
supports each claim. If the best retrieved passage scores below a relevance threshold, the system should
not generate an answer at all; it should state that the documents do not contain enough evidence. Refusing
to answer is better than producing a confident answer without support. Citations let users verify the
answer and make errors visible.

## Advanced Techniques

Query rewriting reformulates vague or conversational questions into standalone search queries. Query
decomposition splits a complex question into sub-questions that are retrieved separately. Graph-based
retrieval (GraphRAG) extracts entities and relationships into a knowledge graph and follows those
relationships to find related passages that do not share words with the question.

## Common Failure Modes

| Failure | Symptom | Typical fix |
|---|---|---|
| Retrieval miss | The answer exists but is not retrieved | Hybrid retrieval, better chunking, query rewriting |
| Wrong chunk boundaries | Retrieved text lacks the key sentence | Overlap, structure-aware chunking |
| Context overload | Relevant passage is buried among irrelevant ones | Reranking, fewer chunks in the prompt |
| Unsupported answer | Claims not present in the sources | Strict grounding prompt, evidence threshold, faithfulness checks |
| Stale index | Answers reflect old document versions | Re-index on document change |

## Evaluation

RAG systems are evaluated at two levels: retrieval quality, using metrics such as Recall@k and MRR, and
answer quality, using faithfulness, relevance and citation correctness. The AI System Evaluation guide
defines these metrics.

Synthetic document created for a demonstration knowledge base.
