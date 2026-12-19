# Model Evaluation Metrics

Choosing the right evaluation metric is as important as choosing the model. This guide explains the
metrics used for classification models and how to select a decision threshold.

## The Confusion Matrix

A binary classifier's predictions fall into four groups. True positives (TP) are positive cases predicted
as positive. False positives (FP) are negative cases wrongly predicted as positive. False negatives (FN)
are positive cases the model missed. True negatives (TN) are negative cases correctly predicted as
negative. All classification metrics are computed from these four counts.

## Accuracy, Precision and Recall

Accuracy is the share of all predictions that are correct: (TP + TN) divided by the total. Precision is
TP / (TP + FP), the share of positive predictions that are correct. Recall, also called sensitivity, is
TP / (TP + FN), the share of actual positives that the model finds. Precision matters when false alarms
are expensive; recall matters when missing a positive case is expensive.

The F1 score is the harmonic mean of precision and recall: 2 x precision x recall / (precision + recall).
It is high only when both precision and recall are high.

## Worked Example

A fraud model is evaluated on 10,000 transactions, of which 120 are fraudulent. It produces 80 true
positives, 20 false positives, 40 false negatives and 9,860 true negatives.

| Metric | Calculation | Result |
|---|---|---|
| Accuracy | (80 + 9,860) / 10,000 | 99.4% |
| Precision | 80 / (80 + 20) | 0.80 |
| Recall | 80 / (80 + 40) | 0.667 |
| F1 score | 2 x 0.80 x 0.667 / (0.80 + 0.667) | 0.727 |

The accuracy of 99.4% looks excellent, yet a model that never predicts fraud would still reach 98.8%
accuracy. Accuracy is misleading on imbalanced data, which is why fraud and churn models are judged on
precision, recall and F1.

## ROC-AUC and PR-AUC

The ROC curve plots the true positive rate against the false positive rate across all thresholds, and
ROC-AUC summarises it as a single number where 0.5 is random and 1.0 is perfect. When positives are rare,
ROC-AUC can look optimistic because the large number of true negatives keeps the false positive rate low.
The precision-recall curve and its area (PR-AUC) focus on the positive class and are preferred for rare
events.

## Choosing a Threshold

A classifier outputs a score, and the threshold converts that score into a decision. Lowering the
threshold increases recall and decreases precision; raising it does the opposite. The threshold should
be chosen on the validation set by comparing the business cost of a false positive with the cost of a
false negative, not left at the default of 0.5.

## Calibration

A model is calibrated when its predicted probabilities match observed frequencies: among cases scored at
0.8, about 80% should be positive. Calibration matters whenever probabilities are used directly, for
example to compute expected costs. Logistic regression is usually well calibrated; boosted trees often
need calibration with methods such as isotonic regression.

## Good Evaluation Practice

The test set is used once, after all modelling choices have been made; repeatedly tuning against the test
set turns it into a second validation set and inflates the reported results. Metrics are reported with
the size of the evaluation set, and important models are also evaluated on relevant segments, such as
new versus existing customers.

Synthetic document created for a demonstration knowledge base.
