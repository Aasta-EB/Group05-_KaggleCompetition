# MLP defense notes — checked against submitted code, 9 December 2026

These notes describe Ayça's version 379906921 and Mina's version 380396699.
They are not invented training results. Both submitted Kaggle runs use submit
mode and do not provide the full executed CV/validation comparison.

## What goes into the network?

The raw examples contain two texts and language information. Cleaning normalizes
Unicode, decodes HTML entities and collapses whitespace while retaining roles,
case, punctuation and negation. The number of raw dataframe columns is **not**
the number of input neurons. The fitted vectorizer/feature pipeline determines it.

The MLP combines four separate TF-IDF blocks (word 1–2 and character 2–4 n-grams
for premise and hypothesis), scaled numeric pair/POS features, language one-hot,
and frozen LaBSE pair vectors `[u, v, |u-v|, u*v, cosine]`. LaBSE's 3,073 pair
dimensions are scaled then reduced by a training-only whitened PCA to 256.

Our RF transfer using this representation measured **40,325** input columns on
the saved training partition. This is measured for our fit; the MLP's own fitted
`n_features_in_` must still be exported. Vocabulary sizes can vary by CV fold.
The printed **12,549** columns in the submitted notebooks are only a 300-row
demonstration **without LaBSE**, not the final fitted network's input size.

## Architecture, functions and training

| Question | Answer supported by code |
| --- | --- |
| Hidden layers | One, with 128 neurons, in both submitted models |
| Hidden-size search | `(128,)` versus `(256,)`; obtain actual grouped-CV scores before claiming why 128 won |
| Output layer | Three units: entailment, neutral and contradiction |
| Hidden activation | ReLU (scikit-learn default): introduces nonlinearity |
| Output activation | Softmax for this three-class single-label problem; produces probabilities summing to one |
| Loss | Multiclass log loss/cross-entropy plus L2 weight regularization; penalizes incorrect confident predictions |
| Optimizer | Adam (default), initial learning rate 0.001; minibatch gradient updates with adaptive moments |
| Batch size | 512 |
| Maximum epochs | 60; this is a limit, not evidence that 60 epochs were actually run |
| Early stopping | Internal random 10% training holdout, `n_iter_no_change=5`, restore best validation-score weights |
| Actual epochs | Export `n_iter_` from each fitted MLP; currently not recorded in the inspected outputs |
| Seed | 42 |
| Alpha | Ayça submitted 0.0001; Mina submitted 0.01 |
| Alpha search | 0.0001, 0.001, 0.01; paired with two hidden sizes = six settings, three grouped folds = 18 CV fits per MLP representation |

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

The intended controls are grouped training-only CV for hyperparameters, L2 alpha,
a modest single hidden layer, early stopping, a fixed external grouped validation
set, and train-versus-validation/per-class/language diagnostics. The internal
early-stopping split is **not grouped**, a documented limitation. Prior exposure
to the shared external validation must also be acknowledged.

Bias and overfitting are different: stronger regularization or a smaller network
can reduce variance but can also underfit. Compare actual train/CV/validation
scores and learning curves rather than assuming every change helps. Language
imbalance and small non-English subsets require counts and careful conclusions.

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
