# MLP on the original Random Forest features

I ran this experiment to answer one question: if I keep the way I describe each
sentence pair fixed and swap the 240-tree Random Forest for a small neural network,
does the classifier get more answers right? The comparison uses the original
forest's input definition and matches its validation predictions by example ID.

## What goes into the network

I start with the premise, the hypothesis, and the language of the pair. I use
Unicode and whitespace normalization, with a separate indicator for missing text.
I keep premise and hypothesis roles separate and retain cues such as negation and
numbers. The network receives 2,557 numeric inputs per pair:

| Input block | Columns | What it describes |
|---|---:|---|
| Selected word and character TF-IDF | 2,500 | Words and character fragments that distinguish texts, with separate columns for each sentence role |
| Pair indicators | 20 | Length, overlap, negation, numbers, and missing-text signals |
| POS features | 22 | English and Russian tag proportions and differences, plus a tagger availability indicator |
| Language indicators | 15 | One indicator per language |

The original forest uses this same representation, down to the TF-IDF settings,
chi-square selection, and POS support. I kept the original feature values for
MLP too. An MLP-specific scaler is a reasonable separate experiment because some
pair indicators have a larger numerical range than TF-IDF. It would change the
input treatment, so I left that choice outside this comparison.

## How I chose the settings

I used the 9,667 training examples and their three saved folds. The folds keep
identical normalized premises together. On each round I learned the vocabulary,
TF-IDF weights, chi-square feature selection, and language categories from the
two training folds. I applied the fitted transformation to the held fold. The
English and Russian POS taggers are fixed; they do not train on our NLI labels.

I tried a single hidden layer with 128 or 256 units, L2 regularization of
`0.0001` or `0.01`, and checkpoints at 12, 24, and 36 epochs. A wider layer can
learn more patterns but also has more weights to estimate. A larger `alpha`
penalizes larger weights more strongly. The three epoch budgets test how much
training helps before fitting noise starts to dominate. I trained each of the
four width-and-regularization combinations once per fold and measured it at
three checkpoints. This gave 12 training trajectories and 36 fold measurements.
I ranked settings by mean CV accuracy, then macro-F1, and froze the winner before
scoring the external validation set. I used its 2,453 saved examples for the
final comparison. The team has already seen that split in earlier work, so it
should be called shared validation, rather than a new blind test.

## How the MLP learns

Each hidden unit adds up its inputs using weights, adds a bias, and then applies
ReLU. ReLU lets the network express relationships beyond a single linear rule.
The output layer uses softmax to give probabilities for entailment, neutral, and
contradiction. Cross-entropy penalizes low probability on the correct answer.
Adam uses gradients to update the weights and biases, starting at a learning
rate of 0.001. The batch size is 512 pairs, kept fixed as a practical training
budget. The training code uses seed 42 for initialization and shuffling.

An epoch means one pass through the training examples. I chose the number of
epochs using the grouped CV results and trained the final validation model for
exactly that count. Using fixed epoch checkpoints keeps the estimator from
making its own random row-based validation split. The numerical weights and
biases are learned parameters. The saved metrics record the shapes of the two
weight matrices and the two bias vectors, the effective input width, the
parameter count, and how many epochs ran.

## Reproduce the comparison

With the project's pinned Block 1 dependencies and the three official Kaggle
CSV files under `data/`, run:

```bash
python -m block1.hamdi_feature_mlp
```

The script uses the existing split and CV manifests. It checks the input files
against the hashes from the original Random Forest run. The same training-only
checks apply if you pass `--data-dir` to point to a different copy of the input
files or `--out` to write the report elsewhere.

| Saved result | What to look at |
|---|---|
| `plan.json` | Versions, seed, file hashes, settings, and selection rule |
| `cv_folds.csv`, `cv_feature_times.csv`, `cv_results.csv` | Actual trial scores and stage runtimes |
| `selection.json`, `metrics.json`, `training_loss.csv` | Selected settings, fitted architecture, final measurements, and training loss |
| `classification_report.json`, `confusion_matrix.csv`, `language_metrics.csv` | Precision, recall, and F1 by class, where the model is confused, and results by language with row counts |
| `validation_predictions.csv`, `paired_rf_mlp_predictions.csv` | Individual predictions, probabilities, and the one-to-one forest comparison |
