# Classification and Regression

Classification and regression are the two main supervised learning tasks. Regression predicts a
continuous value such as next month's revenue, while classification predicts a category such as whether
a transaction is fraudulent.

## Linear Regression

Linear regression models the target as a weighted sum of the input features and fits the weights by
minimising the sum of squared errors (ordinary least squares). It is fast, interpretable and a strong
baseline, but it assumes a linear relationship and is sensitive to outliers.

Regression models are evaluated with three common metrics:

| Metric | Definition | Property |
|---|---|---|
| MAE (mean absolute error) | Average absolute difference between prediction and actual value | Easy to explain, robust to outliers |
| RMSE (root mean squared error) | Square root of the average squared error | Penalises large errors more heavily than MAE |
| R-squared | Share of the target's variance explained by the model | 1 is perfect, 0 is no better than predicting the mean |

## Logistic Regression

Despite its name, logistic regression is a classification algorithm. It passes a linear combination of
the features through the sigmoid function to produce a probability between 0 and 1. A threshold, 0.5 by
default, converts the probability into a class. The threshold should be tuned to the business cost of
false positives and false negatives, as described in the Model Evaluation Metrics guide.

## Decision Trees and Ensembles

A decision tree splits the data with a sequence of if-then rules. Trees are easy to interpret and handle
non-linear relationships, but a single deep tree overfits easily.

A random forest trains many decision trees on bootstrap samples of the data (bagging) and averages their
predictions. Averaging reduces variance, so random forests are robust and need little tuning.

Gradient boosting builds trees sequentially, each new tree correcting the errors of the trees before it.
With a learning rate of around 0.1 and early stopping, gradient boosting is usually the most accurate
choice for tabular business data, but it is more sensitive to hyperparameters than a random forest.

## Choosing an Algorithm

| Algorithm | Task | Strengths | Weaknesses |
|---|---|---|---|
| Linear regression | Regression | Interpretable, fast | Only linear patterns |
| Logistic regression | Classification | Calibrated probabilities, interpretable | Only linear decision boundaries |
| Decision tree | Both | Human-readable rules | Overfits, unstable |
| Random forest | Both | Robust, little tuning | Larger and slower to predict |
| Gradient boosting | Both | Highest accuracy on tabular data | Needs careful tuning |
| k-nearest neighbours | Both | No training phase | Slow predictions, needs feature scaling |

Start with a linear or logistic regression baseline, then try gradient boosting if the baseline is not
accurate enough. Prefer the simpler model when the accuracy difference is small, because it is easier to
explain and maintain.

## Imbalanced Classes

When one class is rare, as in fraud detection or churn prediction, a model can reach high accuracy by
always predicting the majority class. Imbalance is handled with class weights, resampling techniques such
as oversampling the minority class, and threshold tuning. Models trained on imbalanced data must be
evaluated with precision, recall and PR-AUC rather than accuracy.

Synthetic document created for a demonstration knowledge base.
