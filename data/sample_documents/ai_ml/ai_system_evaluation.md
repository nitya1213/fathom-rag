# AI System Evaluation

AI systems must be evaluated systematically before release and after every significant change. This
guide defines the evaluation datasets, the retrieval and answer metrics and the release criteria used for
search and question-answering systems.

## Golden Datasets

An evaluation starts with a golden dataset: a fixed set of realistic questions, each with an expected
answer and the documents or passages that contain the evidence. The dataset should cover all major topics
and difficulty levels, include questions that need several documents, and include questions that cannot
be answered from the collection. It is split into a development set, used while tuning, and a held-out test
set, used only for final reporting, to avoid overfitting the system to the evaluation.

## Retrieval Metrics

Retrieval metrics compare the ranked list of retrieved passages with the passages labelled as relevant.

- **Precision@k**: the share of the top k results that are relevant.
- **Recall@k**: the share of all relevant passages that appear in the top k results.
- **Hit Rate@k**: the share of questions with at least one relevant passage in the top k.
- **MRR (mean reciprocal rank)**: the average of 1 / rank of the first relevant result. A first relevant
  result at rank 1 scores 1.0, at rank 2 scores 0.5 and at rank 4 scores 0.25.
- **nDCG**: a ranking metric that gives more credit to relevant results near the top and supports graded
  relevance.

For example, if the first relevant passage appears at rank 1 for one question, rank 2 for the second and is
missing for the third, the MRR is (1 + 0.5 + 0) / 3 = 0.5.

## Answer Metrics

- **Faithfulness**: whether every claim in the answer is supported by the retrieved context.
- **Answer relevance**: whether the answer addresses the question that was asked.
- **Citation correctness**: whether the cited passages actually support the statements they are attached
  to.
- **Refusal accuracy**: whether the system declines to answer questions that the documents cannot answer,
  without refusing answerable ones.

Faithfulness and correctness are different: an answer can be faithful to a wrong passage. Both must be
measured.

## Automated Judges

Language models can be used as judges to score answers at scale. LLM judges have known biases: position
bias (preferring the first answer shown), verbosity bias (preferring longer answers) and self-preference
(preferring outputs from the same model family). Judge scores must be validated against human ratings on a
sample, and judges are treated as an optional supplement to deterministic metrics rather than a
replacement.

## Comparing System Versions

Changes are compared on the same dataset with the same ground truth. Online experiments compare versions
with real users using an A/B test with a significance level of 0.05, as described in the experimentation
guide. Results are reported per category so that improvements on one type of question do not hide
regressions on another.

## Release Criteria

A new version is released only if it does not reduce Recall@5 or faithfulness on the test set by more than
two percentage points and does not increase the rate of wrongly answered unanswerable questions.

Synthetic document created for a demonstration knowledge base.
