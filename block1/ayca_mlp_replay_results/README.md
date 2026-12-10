# Independent replay of MLP + LaBSE

The recorded Kaggle version uses 128 hidden units and alpha 0.0001.
The replay keeps that configuration and the original frozen feature
caches on the shared validation split. A separate six-setting
training-fold search slightly favored alpha 0.001 with the same width.
Each setting reached 61.52% shared validation accuracy. The competition
score of 58.113% belongs to the downloaded Kaggle submission.
[Block 1 assessment and reproduction](../09_Block1_Team_Assessment.ipynb#reproduction).

| Saved record | Purpose |
| --- | --- |
| published_submission.json | Version, official prediction count and checksum for the competition file. |
| published_settings and cv_selected records | Runtime, metrics, predictions and probabilities for each validation fit. |
| cv_fold_manifest.csv, cv_fold_results.csv, cv_results.csv and cv_selection.json | Grouped folds, individual trials, aggregate scores and selected settings. |
| submission_reproduction files | Checksums and agreement from the two independent full-data refits. |
