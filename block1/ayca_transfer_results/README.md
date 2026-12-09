# Random Forest on Ayça's features

This is Hamdi's fixed Random Forest (240 trees, leaf size 2, sqrt feature sampling, seed 42)
with the exact feature builder used by Ayça's MLP + LaBSE, Kaggle version 379906921.
Ayça receives credit for her feature code and frozen caches. Only the classifier changes
relative to her pipeline. Relative to Hamdi's old pipeline, the complete representation changes.

## Recorded results

| Pipeline | Validation Accuracy | Validation Macro-F1 | Kaggle public accuracy |
|---|---:|---:|---:|
| RF240, original features | 54.6678% | 54.1815% | 54.687% |
| RF240, Ayça features | 57.3991% | 56.9115% | 53.012% |
| Ayça MLP + LaBSE | Not verified here | Not verified here | 58.113% |

The transferred representation changes validation accuracy by
+2.731 percentage points.
This is a fixed-model feature-transfer experiment, not a newly tuned optimum.
The validation has been viewed in earlier studies, so it is not a new blind test.
Kaggle public scores and local validation are separate evaluations.

## What was held constant

- Same 9,667 training and 2,453 validation IDs, labels, and RF settings.
- Three saved grouped CV folds from the original experiment. TF-IDF, scaling and
  whitened 256-dimensional LaBSE PCA are fitted inside each training fold only.
- Frozen cached LaBSE vectors and Stanza tags are reused without label training.
- Four TF-IDF blocks (word 1–2 and char_wb 2–4, 10,000 maximum each),
  numeric pair/POS features, language one-hot, and LaBSE pair PCA.
- Swahili has no cached Stanza tags. The LaBSE/POS cache provenance is inherited
  from the teammate's notebook; no claim of independently auditing pretraining overlap.
- No settings were selected using the new validation or Kaggle result.

## Files and reproduction

Run `python -m block1.ayca_transfer`, then `python -m block1.report_ayca_transfer`.
Download the original notebook and all outputs from
https://www.kaggle.com/code/ayagrgl/group05-block1-mlp-histgb-labse/output
before running. The runner uses Downloads under Dropbox/PC by default and copies
the originals to ignored `artifacts/ayca_transfer/`. A first run requires those
downloads; caches are not committed. The source definitions retained here are
extracted from the downloaded notebook, with setup and credential cells excluded.

`plan.json` records original file hashes and fixed protocol; `cv_results.csv`
contains actual three-fold results; `metrics.json`, `classification_report.json`,
`language_metrics.csv`, `confusion_matrix.*`, `validation_predictions.csv`,
`paired_predictions.csv`, and `errors.csv` contain evaluation evidence.
`submission.csv` is the full-data refit prediction file for 5,195 test examples.
`full_fit.json` records the local fit's hash. Check `kaggle/submission_evidence.json`
for the current platform submission status and score. `08_Kaggle_RF_Ayca_Executed.ipynb`
retains the actual Kaggle execution. The Kaggle-generated CSV and platform metrics
are in `kaggle/`; all 5,195 test and 2,453 validation hard predictions match local.
CSV byte hashes differ only because Windows uses CRLF and Kaggle uses LF.

The new pipeline improves local validation but scores lower on Kaggle than both
the original forest and Ayça's MLP. This is not a failed execution, and the score
is not replaced by the validation accuracy. Representation changes may behave
differently across evaluation samples; the score alone does not establish a cause.
This experiment is not automatically declared the group's final submission.

Block 2's historical controlled comparison remains unchanged. This experiment
does not replace its baseline or attach topic results to a different representation.
