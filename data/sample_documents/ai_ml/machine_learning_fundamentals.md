# Machine Learning Fundamentals

Machine learning builds models that learn patterns from data instead of following hand-written rules.
This document introduces the core concepts that every practitioner should understand before training a
model.

## Types of Machine Learning

- **Supervised learning** learns a mapping from inputs to known labels. Classification predicts a category
  and regression predicts a number.
- **Unsupervised learning** finds structure in unlabelled data, for example clustering customers into
  segments or reducing the number of dimensions.
- **Reinforcement learning** trains an agent to choose actions that maximise a reward signal through
  trial and error.

## Training, Validation and Test Sets

Data is split into three parts. The training set is used to fit model parameters, the validation set is
used to choose hyperparameters and compare models, and the test set is used once at the end to estimate
performance on unseen data. A common split is 70% training, 15% validation and 15% test. For time-ordered
data the split must respect time: the model is trained on the past and evaluated on later periods, never
on randomly shuffled rows.

## Overfitting and Underfitting

A model overfits when it memorises noise in the training data: training error is low but validation
error is high. A model underfits when it is too simple to capture the real pattern, so both errors are
high. Overfitting is reduced by collecting more data, simplifying the model, regularisation and early
stopping. Underfitting is reduced by adding informative features or using a more flexible model.

## The Bias-Variance Trade-off

Prediction error can be decomposed into bias, variance and irreducible noise. Bias is error from overly
simple assumptions; variance is error from sensitivity to the particular training sample. Increasing
model complexity lowers bias but raises variance, and the best model balances the two.

## Regularisation

Regularisation adds a penalty on model complexity to the training objective. L1 regularisation (lasso)
penalises the sum of absolute coefficient values and drives some coefficients to exactly zero, which
performs feature selection. L2 regularisation (ridge) penalises the sum of squared coefficients and
shrinks all coefficients toward zero without eliminating them, which works well when many features are
correlated. The penalty strength is a hyperparameter chosen on the validation set.

## Cross-Validation

In k-fold cross-validation the training data is divided into k folds; the model is trained k times, each
time holding out a different fold for validation, and the scores are averaged. Five folds (k = 5) is the
default. Cross-validation gives a more reliable estimate than a single validation split, especially on
small datasets, at the cost of training the model k times.

## Data Leakage

Data leakage happens when information that would not be available at prediction time influences
training. Examples are features derived from the target, using future data to predict the past, and
fitting a scaler or encoder on the full dataset before splitting. Leakage produces excellent offline
metrics that collapse in production, so every preprocessing step must be fitted on the training data
only.

## Features and Baselines

Feature engineering turns raw data into informative inputs, for example ratios, counts over time windows
or encoded categories. Every project starts with a simple baseline, such as predicting the most frequent
class or the historical average, so that the value of a more complex model can be measured against it.

Synthetic document created for a demonstration knowledge base.
