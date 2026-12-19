# Natural Language Processing Fundamentals

Natural language processing (NLP) enables computers to analyse, understand and generate human language.
This document covers the text processing steps and models that underpin search, classification and
language generation systems.

## Tokenisation

Tokenisation splits text into units called tokens. Word tokenisation splits on spaces and punctuation but
cannot represent words that were not seen during training. Subword tokenisation methods such as Byte Pair
Encoding (BPE) and WordPiece break rare words into frequent pieces, for example "unhappiness" into "un",
"happi" and "ness", so that any word can be represented with a fixed vocabulary. Modern language models
use subword tokenisers.

## Normalisation: Stemming and Lemmatisation

Stemming removes word endings with simple rules, so "connected", "connecting" and "connection" all become
"connect"; it is fast but can produce non-words such as "studi". Lemmatisation uses vocabulary and grammar
to return the dictionary form of a word, so "better" becomes "good" and "was" becomes "be". Lemmatisation
is more accurate but slower. Stop words such as "the" and "of" are often removed for keyword search, but
they are kept for models that need full sentences.

## Bag-of-Words and TF-IDF

The bag-of-words representation counts how often each word appears in a document and ignores word order.
TF-IDF weights each term by its frequency in the document (term frequency) multiplied by how rare it is
across the collection (inverse document frequency), so that distinctive words count more than common
ones.

## BM25

BM25 is the standard ranking function for keyword search and improves on TF-IDF in two ways. First, term
frequency saturates: the tenth occurrence of a word adds much less than the first. The parameter k1
controls saturation and typically lies between 1.2 and 2.0. Second, BM25 normalises for document length so
that long documents do not win simply by containing more words; the parameter b controls this
normalisation and is usually set to 0.75. BM25 excels at exact matches of names, codes and rare terms, but
it cannot match synonyms or paraphrases.

## Named Entity Recognition

Named entity recognition (NER) finds and labels entities in text, such as people, organisations,
locations, dates and amounts. NER is used to extract structured data from documents and to build
knowledge graphs, where recognised entities become nodes and the relationships between them become edges.

## From Sequence Models to Transformers

Recurrent neural networks (RNNs) and LSTMs process text one token at a time, which makes them slow to
train and weak at long-range dependencies. The transformer architecture replaced recurrence with
self-attention, which lets every token attend to every other token in parallel. Transformers are the
foundation of modern embedding models and large language models.

## Evaluating NLP Systems

Classification tasks use precision, recall and F1. Machine translation is often evaluated with BLEU and
summarisation with ROUGE, which measure word overlap with reference texts. Overlap metrics are cheap but
reward wording rather than meaning, so important systems are also reviewed by people.

Synthetic document created for a demonstration knowledge base.
