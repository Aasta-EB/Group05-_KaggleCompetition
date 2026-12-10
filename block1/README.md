# Block 1 · Multilingual natural language inference

The same 2,453 validation IDs support the classifier comparison. The
first experiment holds the original TF-IDF and POS features fixed and
compares a Random Forest with an MLP. The later experiments compare
pipelines that also use frozen LaBSE embeddings. Changing both
representation and classifier answers a different experimental question,
so the assessment lists those comparisons explicitly.

| Evidence | What it records |
| --- | --- |
| [Exploratory analysis](../01_data_loading_eda.ipynb) and [preprocessing](../preprocessing/01_NLI_Preprocessing.ipynb) | Label balance, language coverage, repeated premises and the reasoning behind the grouped split. |
| [Executed baseline](evidence/04_Final_Block1_Review.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aasta-EB/Group05-_KaggleCompetition/blob/Delivery-Final/block1/evidence/04_Final_Block1_Review.ipynb) | The training-fold search, selected forest and verification of its validation predictions. |
| [Executed feature transfer](evidence/08_Kaggle_RF_Ayca_Executed.ipynb) | The recorded Kaggle run for the Random Forest with the LaBSE feature pipeline. |
| [Assessment notebook](09_Block1_Team_Assessment.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aasta-EB/Group05-_KaggleCompetition/blob/Delivery-Final/block1/09_Block1_Team_Assessment.ipynb) | The shared comparison, reasons for model choices, language and class counts, and example errors. |
| [Competition record](KAGGLE_FINAL_EVIDENCE.md) | Score, time, version and checksum for the selected Kaggle submission. |
| [Colab results](mina_colab_results.json) | Saved grouped-CV and validation tables from the full four-way Random Forest and MLP comparison. The executed notebook is included under block1/evidence in the Campus bundle. |

## Supporting records

| Directory or file | Purpose |
| --- | --- |
| [Shared split](../preprocessing/split_manifest.csv) | One row per ID with its fixed partition. Training, evaluation and both notebooks use these same assignments. |
| [results](results) | Early data-quality record and the training-fold ID assignments used in the original searches and the same-feature MLP test. |
| [refinement_results](refinement_results) | Random Forest and decision tree tuning and held-out comparisons. The plan and selection files document the settings; the fold results show the search; prediction files match scores and errors by ID. |
| [ayca_transfer_results](ayca_transfer_results) | Random Forest with the MLP's LaBSE feature pipeline. The Python export records the credited transformer definitions, the plan records settings and input checksums, and the score tables and prediction file preserve the executed comparison. |
| [hamdi_feature_mlp_results](hamdi_feature_mlp_results) | MLP trained on the original forest features. Fold tables record the width, regularization and epoch trials. Other outputs capture fitted dimensions, runtimes, validation errors and learning curves. |
| [ayca_mlp_replay_results](ayca_mlp_replay_results) | Independent validation and refit of the published MLP settings. The Kaggle and replay hashes identify their respective prediction files. |

The notebooks display the main comparisons. The structured CSV and JSON files
let the report recalculate metrics and match individual predictions. The
[dependency list](../requirements-block1.txt) records the package versions for
the report environment; the assessment records the separate replay environment.
