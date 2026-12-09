# Ayça's MLP + LaBSE on the shared validation set

The [Ayça Kaggle notebook, version 379906921](https://www.kaggle.com/code/ayagrgl/group05-block1-mlp-histgb-labse?scriptVersionId=379906921) generated the archived CSV in submit mode. This is the original CSV that received **58.113%** on the public leaderboard. It has 5,195 predictions in official test ID order. Its raw SHA-256 is `1ade1f87ff43b503a467faecb702c862aee6629877c3c75ae84f7e551e5608b2`. The [evidence note](../KAGGLE_FINAL_EVIDENCE.md) records the timestamp, ranks and the independent full-data refit.

The Kaggle notebook refits on all labelled rows for the competition. I ran a separate replay on the shared split because comparing models requires predictions on the same unseen rows. I used the original feature definitions, frozen POS and LaBSE caches, published MLP settings and seed. The replay learns the vocabularies, scaling, PCA and MLP weights on the 9,667 training examples. The predictions and metrics use the 2,453 held-out examples. Here "held out" describes the fit in this run. The group has previously inspected this validation partition.

The independent CV replay tests 128 and 256 hidden units with three values of `alpha` over three grouped training folds. More units give the model more capacity and cost more time. Alpha controls how much the model penalizes large weights. Every trial within a fold uses the same feature matrix fitted on that fold's training rows. The internal early-stopping split of the MLP follows the original random 10% procedure inside each training portion. It does not keep premise groups together, so its score can be optimistic. The external validation and outer CV folds keep identical normalized premises apart.

The replay reports its own results. The submitted settings came from the published Kaggle version. If the CV replay selects another configuration, report the difference and keep the original competition score tied to its original file.

The six settings were fitted in all three folds. The replay's 128-unit,
alpha 0.001 model leads at 60.8715% mean CV accuracy. The submitted 128-unit,
alpha 0.0001 configuration gets 60.8113%. The difference is about 0.06
percentage points. See the fold-level results for the variation behind those
averages. The historical Kaggle submission still uses 0.0001.

## Files and reproduction

| File | What it contains |
|---|---|
| `artifacts/ayca_transfer/kaggle_379906921_submission.csv` | Local copy of the exact archived CSV |
| `published_submission.json` | Kaggle link and checksums for the archived CSV |
| `submission_reproduction.json`, `submission_reproduction_linux.json` | Comparison against the competition predictions from two independent full-data refits |
| `published_settings_metrics.json` | Shared validation scores, class metrics, actual epochs, architecture, curves and timings for the replay |
| `published_settings_validation_predictions.csv` | Validation IDs, labels, predictions and probabilities from the replay |
| `published_settings_language_metrics.csv` | Accuracy, macro-F1 and sample counts by language |
| `cv_fold_manifest.csv`, `cv_fold_results.csv`, `cv_results.csv`, `cv_selection.json` | Grouped CV membership, individual fits, mean scores and the selected setting once all trials finish |

Place the exact Kaggle notebook and downloaded original output archive at `artifacts/ayca_transfer/ayca_original.ipynb` and `artifacts/ayca_transfer/kaggle_outputs.zip`. Unpack the archive's three cache files into `artifacts/ayca_transfer/cache/`. These caches originate in Ayça's private notebook output. A teammate with access can download them from the original version's Output page. Keep them out of source control. The replay checks the original input hashes before loading the caches and checks the split IDs against the repository manifest.

In a Python 3.13 environment, install `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `threadpoolctl` and `matplotlib`. Run from the repository root with the official CSVs in `data/`.

```text
python -m block1.ayca_mlp_replay --stage all
```

Use `--stage published-settings` to evaluate just the submitted configuration
on validation, `--stage grid` to run the training-only search, or
`--stage submission-check` to retrain for competition and compare against the
archived file. The validation and CV replay used a Windows CPU. Two
competition refits, on Windows and Linux, produced the same replay decisions
with matching numerical package versions. The times here are local
measurements. Kaggle's runtime also includes setup, exploration, tagging and
embedding work.
