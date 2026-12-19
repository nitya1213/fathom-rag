# Embeddings and Vector Search

An embedding is a list of numbers (a vector) that represents the meaning of a piece of text, an image or
another object. Similar items have vectors that are close together, which makes it possible to search by
meaning instead of by exact words.

## Embedding Models and Dimensions

Sentence embedding models map a sentence or passage to a fixed-length vector. Common dimensions are 384,
768 and 1,536. Higher-dimensional embeddings can capture more nuance but need more memory and make search
slower; a 384-dimensional model is often sufficient for retrieval over business documents. Vectors
produced by different embedding models are not comparable, so changing the model requires re-embedding
the entire collection.

## Similarity Measures

Cosine similarity measures the angle between two vectors and ignores their length; it ranges from -1 to 1.
The dot product also depends on vector length. Euclidean distance measures the straight-line distance
between vectors. When vectors are normalised to unit length, cosine similarity and the dot product give
the same ranking, which is why many systems normalise embeddings when they are stored.

## Bi-Encoders and Cross-Encoders

A bi-encoder embeds the query and each document independently, so document vectors can be computed once
and indexed; this makes retrieval fast. A cross-encoder reads the query and a document together and
outputs a relevance score. Cross-encoders are more accurate because they model the interaction between
query and document words, but they are far too slow to apply to a whole collection. They are therefore
used to rerank a short list of candidates returned by a bi-encoder or by keyword search.

## Approximate Nearest Neighbour Search

Exact nearest neighbour search compares the query with every stored vector, so its cost grows linearly
with the collection size. Approximate nearest neighbour (ANN) indexes trade a small loss of recall for a
large gain in speed.

HNSW (Hierarchical Navigable Small World) builds a multi-layer graph in which each vector is connected to
its neighbours. The parameter M sets the number of connections per node, typically 16, and the parameter
ef_search sets how many candidates are explored at query time. A higher ef_search gives better recall but
slower queries. HNSW supports incremental inserts and offers excellent query speed, but it uses more memory
than other indexes.

IVF (inverted file) indexes cluster the vectors and search only the clusters closest to the query; the
parameter nprobe sets how many clusters are searched. IVF uses less memory than HNSW but must be retrained
when the data distribution shifts. Product quantisation compresses vectors into short codes, reducing
memory use substantially at some cost in accuracy, and is often combined with IVF.

## Measuring ANN Quality

The quality of an ANN index is measured as recall@k: the share of the true k nearest neighbours that the
index returns. A typical production target is a recall@10 of at least 0.95 compared with exact search.

## Metadata Filtering

Real applications filter by metadata such as document type, date or access rights. Filtering during the
search (pre-filtering) guarantees k results that satisfy the filter, while filtering after the search
(post-filtering) is simpler but can return fewer than k results when the filter is selective.

Synthetic document created for a demonstration knowledge base.
