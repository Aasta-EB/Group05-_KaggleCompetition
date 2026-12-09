# MLP defense notes — checked against submitted code, 9 December 2026

I use these notes to explain the two MLP experiments we can show on our
shared validation examples. The Kaggle scores come from Ayça's version
379906921 and Mina's version 380396699. The fitted measurements below come
from our local experiments. Mina's original full Colab run is still to be shared.

## What goes into the network?

The raw examples contain two texts and language information. Cleaning normalizes
Unicode, decodes HTML entities and collapses whitespace while retaining roles,
case, punctuation and negation. The number of raw dataframe columns is **not**
the number of input neurons. The fitted vectorizer/feature pipeline determines it.

The MLP combines four separate TF-IDF blocks (word 1–2 and character 2–4 n-grams
for premise and hypothesis), scaled numeric pair/POS features, language one-hot,
and frozen LaBSE pair vectors `[u, v, |u-v|, u*v, cosine]`. LaBSE's 3,073 pair
dimensions are scaled then reduced by a training-only whitened PCA to 256.

My own MLP takes **2,557 inputs**. I start with 34,000 available TF-IDF columns
on this fit, keep 2,500 through training-only chi-square selection, and append
20 pair, 22 POS and 15 language columns. Ayça's replay takes **40,325 inputs**,
with 40,000 TF-IDF, 54 pair and POS, 15 language and 256 LaBSE PCA columns.
Vocabulary sizes can vary by fold. The historical 12,549 figure comes from the
small 300-row demonstration with LaBSE switched off.

| Fitted validation run | Weights | Biases | Learned values | Epochs |
| --- | --- | --- | ---: | ---: |
| MLP on my features | 2,557 × 128 and 128 × 3 | 128 and 3 | 327,811 | 12 |
| Ayça replay, published settings | 40,325 × 128 and 128 × 3 | 128 and 3 | 5,162,115 | 8 |

These are shapes from the fitted models. The weights and biases are
initialized from the seed and learned from the training pairs. The bias
lets the unit shift where it activates. In the Ayça replay, early stopping
ran eight epochs and restored the weights with the best internal score.

## Architecture, functions and training

| Question | Answer supported by code |
| --- | --- |
| Hidden layers | One, with 128 neurons, in both submitted models |
| Hidden-size search | Compare one layer of 128 and 256. A wider layer can learn more combinations and has more parameters to estimate. |
| Output layer | Three units: entailment, neutral and contradiction |
| Hidden activation | ReLU (scikit-learn default): introduces nonlinearity |
| Output activation | Softmax for this three-class single-label problem; produces probabilities summing to one |
| Loss | Multiclass log loss/cross-entropy plus L2 weight regularization; penalizes incorrect confident predictions |
| Optimizer | Adam (default), initial learning rate 0.001; minibatch gradient updates with adaptive moments |
| Batch size | 512 pairs per update. It was a fixed runtime choice. |
| Maximum epochs | Ayça replay and Kaggle source allow up to 60. My MLP compares fixed budgets of 12, 24 and 36. |
| Early stopping | Ayça replay uses an internal random 10% training holdout and stops with patience 5. My MLP chooses an epoch budget with grouped CV. |
| Seed | 42 |
| Alpha | Ayça submitted 0.0001; Mina submitted 0.01 |
| Alpha search | Ayça replay tests 0.0001, 0.001 and 0.01. My MLP tests 0.0001 and 0.01 at each width and epoch checkpoint. |

`max_iter=60` refers to epochs for this stochastic solver, not 60 individual
minibatch updates. Early stopping monitors the estimator's internal validation
score (classification accuracy here), not a Keras-style `val_loss` callback.

## Weights and biases

We chose the architecture and regularization, not individual numerical weights.
Weights and biases are randomly initialized under the seed and updated from
training data by backpropagation and Adam. Each layer computes a weighted sum
plus a bias, followed by its activation. Bias shifts the activation threshold.

The learned arrays are `coefs_` and `intercepts_`. For D inputs and one hidden
layer of 128, the weight shapes are `(D, 128)` and `(128, 3)`, and bias shapes
are `(128,)` and `(3,)`. Nobody needs to memorize millions of fitted values.
If exact arrays are requested, export the actual fitted model; the inspected
notebooks do not save these arrays, so do not present invented values.

## Why use MLP, and how do we control overfitting?

The model is a lecture-covered feedforward classifier that can learn nonlinear
relationships among lexical overlap, syntactic cues and semantic pair vectors.
It outputs class probabilities and complements tree ensembles. It does not
automatically understand logical inference merely because LaBSE vectors are used.

In my MLP, the 128-unit model with alpha 0.01 goes from 53.85% mean CV
accuracy at 12 epochs to 49.28% at 36 epochs. Mean training accuracy rises
from 70.86% to 82.27% over those checkpoints. I chose 12 epochs because it
worked better on the folds it did not learn from. The chosen network scores
53.24% on shared validation. The forest on the same features scores 54.67%.
Ayça's replay with the submitted settings scores 61.52% on that same set.

In the six-setting replay grid, 128 hidden units beat 256 at all three tested
alpha values on mean CV accuracy. The top result was 60.87% with alpha 0.001,
and the historical setting with alpha 0.0001 was close at 60.81%. Both were
actually fitted on the three training folds. These numbers tell us why we
would select the smaller model in this replay. The recorded Kaggle version
uses the original configuration.

I check language imbalance by showing example counts alongside scores.
English dominates the data, and scores can swing on the smaller language
groups. Ayça's internal early-stopping split is random at the row level, so
premises can repeat between those internal rows. The outer folds and the
shared validation split keep identical normalized premises apart.

## Evidence to export before the defense

From the already fitted validation MLP (not a full-data refit scored on its own
training examples), record:

```python
clf = fitted_pipeline.named_steps['clf']
print('input features:', clf.n_features_in_)
print('weight shapes:', [w.shape for w in clf.coefs_])
print('bias shapes:', [b.shape for b in clf.intercepts_])
print('actual epochs:', clf.n_iter_)
print('output activation:', clf.out_activation_)
print('settings:', clf.get_params())
print('loss curve:', clf.loss_curve_)
print('early-stopping scores:', clf.validation_scores_)
```

Also retain the full executed CV table, validation probabilities/predictions,
confusion matrices, per-class/language metrics, runtimes and error explanations.
Six grid points written in source code are not proof those experiments ran.
The exact numeric reasons for choosing 128 units and alpha must refer to those
results, not to the public Kaggle score or a generic preference.
