# Group 05 — UCLM multilingual NLI

Machine Learning 2026/2027 · Contradictory, My Dear Watson.

## Team review — 9 December 2026

See [the current requirement and submission audit](block1/FINAL_REVIEW.md)
and [MLP defense notes](block1/MLP_DEFENSE_NOTES.md). The latest Mina submission
scores 0.58036; Ayça's 0.58113 remains the highest observed team score. Full MLP
CV/validation evidence and final group packaging still need review. The Campus
leaderboard snapshot dated 9 December puts Group05! fourth in the course.

## Block 1 — Random Forest with Ayça's features, 8 December 2026

`block1/06_RF_Ayca_Features_Comparison.ipynb` reviews the feature-transfer
experiment: Hamdi's fixed RF240 with Ayça's MLP + LaBSE representation.
See `block1/ayca_transfer_results/README.md` for measured results, source credit,
the matched validation comparison and reproduction. The original Block 1 and
Block 2 experiments remain separate. The new pipeline was generated and submitted
on Kaggle on 8 December: public accuracy **0.53012**, despite improved local
validation accuracy **0.573991**. This is below the original forest's **0.54687**
and Ayça's MLP + LaBSE **0.58113**. See `block1/08_Kaggle_RF_Ayca_Executed.ipynb`
and `block1/ayca_transfer_results/kaggle/` for the actual execution and evidence.

## Block 2 — local and Colab executions, 5 December 2026

Start with `block2/05_BERTopic_Block2_Colab_Executed.ipynb` for the actual Colab
run, or `block2/04_BERTopic_Block2.ipynb` for the original local CPU run. Both
use the original split and Block 1 NLP/Forest settings. BERTopic with HDBSCAN
finds three non-outlier topics (about 85.11% Colab training noise); K-means
assigns 20 clusters. Topic interpretation includes actual documents,
NLI/language counts and errors. Swahili support and language clustering are
explicit limits. See `block2/COLAB_REVIEW.md` for the platform comparison.

| Colab validation arm | Accuracy | Macro-F1 | Macro-AUROC |
| --- | ---: | ---: | ---: |
| Original Forest | 0.546678 | 0.541815 | 0.734058 |
| + HDBSCAN topic categories | 0.545047 | 0.540434 | 0.732636 |
| + K-means topic categories | 0.543009 | 0.538347 | 0.735571 |

The topic extensions do not improve validation accuracy or macro-F1; the
small K-means AUROC increase does not imply better hard predictions. Compact
checked local outputs are in `block2/results/`, and actual cloud outputs are in
`block2/colab_results/`. Large local caches/models remain in `artifacts/block2/`.
Small clustering differences between environments are documented, not hidden.
The existing Kaggle submission stays unchanged.

## Latest audited workflow — 4 December 2026

Team **Group05!** · Hamdi's Kaggle account **ham469897**.

**Kaggle submission completed on 4 December:** public accuracy **0.54687
(54.687%)**, rank **54** when checked, a new team best (previously 0.47988).
[Successful notebook version 2](https://www.kaggle.com/code/ham469897/uclm-group05-block1-hamdi-audited-nlp?scriptVersionId=378139537)
ran in 122.5 seconds and generated the submitted CSV on Kaggle. Validation and
full-refit predictions matched the local review exactly. See
`block1/refinement_results/kaggle_evidence.json` and the accompanying screenshot.
The score was recorded after the model was frozen; it was not used for tuning.

- Start with `block1/04_Final_Block1_Review.ipynb` for the final rubric review,
  executed comparisons and a fresh reproducibility check.
- Use `block1/05_Kaggle_Offline_Submission.ipynb` for the actual platform refit.
  Attach the official competition and the private input dataset
  `ham469897/uclm-block1-offline-runtime`. No notebook Internet access is needed.
- The selected 240-tree Forest scores **54.6678% validation accuracy** and
  **0.541815 macro-F1**. The earlier 120-tree Forest scored 54.4232% / 0.539941.
  The increase is small. Selection used training-only grouped CV, not these
  validation results or a Kaggle score. The fixed validation had already been
  viewed previously and is not described as a new blind holdout.
- `block1/FINAL_REVIEW.md` maps every Block 1 requirement to evidence and
  documents the remaining limitations and the safe handoff to Block 2.
- `block1/refinement_results/` retains the 30 extra candidate configurations,
  90 fold fits, three finalist comparisons, errors and source/runtime evidence.
  Notebooks 02/03 and `block1/results/` retain the historical 1 December study.

The verified Kaggle account's runtime is Python 3.13 with a different NumPy
already loaded. The offline notebook uses a fresh child process and a separate
pinned-package directory; it never replaces the live notebook's NumPy. Its
checks stop execution if validation or full-refit predictions differ from the
locally reviewed result. Rebuild the private resource bundle with:

```sh
python -m block1.build_offline_resources
```

The bundle contains official PyPI Linux wheels and frozen NLTK POS resources,
with individual checksums in `block1/offline_resource_manifest.json`; it contains
no NLI labels or predictions. Large wheels and fitted binary models stay outside
Git. The executed review notebooks and public repository remain available for
academic inspection.

For Block 2, reuse the exact saved split and fit the baseline on training only.
The full-data Kaggle model must never be scored on validation, because it has
seen those labels.

## Reading the code

Read notebook 04 first: it explains the decisions and shows the actual results.
The Python files keep the reusable work behind those cells:

| File | What to look for |
| --- | --- |
| `block1/features.py` | Keep sentence roles separate; learn vocabulary on training only; append overlap, negation, number and POS features. Comments explain the language-specific choices. |
| `block1/experiment.py` | Audit the data, recover the saved split, tune within grouped training folds and evaluate frozen models. |
| `block1/refine.py` | Define the extra search before fitting, reuse the same folds and select by mean CV accuracy with macro-F1 as the tie-breaker. |
| `block1/deployment_runner.py` | Reproduce validation predictions, then train a separate final model on all labels and generate the test CSV. Hash checks compare outputs; they are not prediction inputs. |
| `block1/build_final_notebooks.py` | Package the review and offline Kaggle workflow. The private POS copy fixes input-folder ownership without disabling NLTK's protection. |

The explanations describe why a step exists, especially where leakage or
multilingual text needs care. POS support is limited to English and Russian;
unsupported languages have explicit flags. A 100% training score is evidence
of memorization here, not a promise of 100% accuracy on unseen examples.

## Block 1: Hamdi's Decision Tree implementation

This work starts from Ayça's EDA branch, preserves
`01_data_loading_eda.ipynb` unchanged, and imports Hamdi's existing
`preprocessing/` outputs unchanged. The original shared preprocessing PR remains
separate. No teammate branch or notebook is overwritten.

- `01_data_loading_eda.ipynb`: Ayça's original executed EDA.
- `preprocessing/01_NLI_Preprocessing.ipynb`: Hamdi's executed shared preprocessing.
- `block1/02_DecisionTree_Block1.ipynb`: executable Colab-compatible experiments and discussion.
- `block1/03_Kaggle_Submission.ipynb`: self-contained full-data refit and prediction notebook.
- `block1/features.py`: conservative normalization, separate TF-IDF roles, pair and POS features.
- `block1/experiment.py`: audit, fixed split, grouped tuning, evaluation, full-data refit.
- `block1/results/`: retained metrics, figures, selected prediction/error evidence and submission.
- `block1/AUDIT.md`: branch review, reuse decisions, assignment rubric and confirmed limitations.

The saved split remains **9,667 training / 2,453 validation**, with no identical
normalized premise in both partitions. Three grouped folds within training select
the model by accuracy (macro-F1 tie-breaker). Validation is reserved for the frozen
comparison. Diagnostic ablations are not eligible as the final model unless they
contain both n-grams and actual POS features. Neither test labels nor leaderboard
feedback are used for tuning.

## Execute locally

Use Python 3.11+ (validated on Python 3.13) and install the pinned packages:

```sh
python -m pip install -r requirements-block1.txt
python -m unittest block1.test_pipeline -v
python -m block1.experiment --data-dir data --output-dir artifacts/block1
python -c "from block1.reporting import build_report; build_report('artifacts/block1')"
```

Obtain **only** the official competition ZIP from the
[Kaggle data page](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)
after accepting its rules. Extract `train.csv`, `test.csv`, and
`sample_submission.csv` into `data/`. The experiment validates shapes, schema,
labels, ID coverage and the exact saved split; it records SHA-256 source hashes.
No credentials are required when the files are already available locally.

The feature code downloads the frozen NLTK English/Russian perceptron tagger
resources only when absent. First-time setup requires Internet. For offline use,
prepare those two resources with NLTK on a connected machine and set `NLTK_DATA`
to the directory containing `taggers/`. Taggers are pretrained for POS, not NLI.

POS covers English/Russian; other languages get zero POS distributions plus an
availability flag. Word/character TF-IDF and numeric pair features still cover
all 15 languages. Negation cues are heuristic, particularly weak for affixal
negation. No claim of full multilingual grammatical analysis is made.

Generated cleaned datasets, fitted transformations/models, complete per-model
errors and predictions are saved under `artifacts/`, which is ignored by Git.
Compact assessment evidence is retained in `block1/results/`. Raw competition
data and large fitted models are not committed. Imported shared preprocessing
CSVs remain unchanged for compatibility with PR #1.

## Execute in Colab or Jupyter

[Open Block 1 in Colab](https://colab.research.google.com/github/Aasta-EB/Group05-_KaggleCompetition/blob/Hamdi-Branch/block1/02_DecisionTree_Block1.ipynb)

Open `block1/02_DecisionTree_Block1.ipynb` and run all cells. Its setup cell can
clone the reviewed code revision; upload the official ZIP when prompted or set
`NLI_DATA_DIR`. By default it reuses the retained, already-executed grouped search
and freshly refits/evaluates the selected Tree and Forest, verifies that their
predictions match the original run, and refits the full-data prediction model.
Other comparison rows retain their original executed evidence.
Set `REPEAT_SEARCH=True` to rerun all search candidates. It displays the resulting reports and figures. The notebook's executed outputs
are retained for inspection without retraining. The separate original EDA
notebook contains the full exploratory work, avoiding another EDA rewrite.

## Kaggle generation and evidence

Import `block1/03_Kaggle_Submission.ipynb` into Kaggle and attach the official
competition data. It is self-contained: it includes the same feature source and
the frozen CV-selected configuration, refits using all 12,120 labels, predicts
all 5,195 test IDs and writes `/kaggle/working/submission.csv`.

Enable Internet for first-time packages/tagger setup, or attach matching offline
NLTK resources and compatible dependencies. The notebook prints actual versions
and runtime. The published competition cap is two hours; local timing is not a
confirmation of Kaggle platform timing. See the
[current competition requirements](https://www.kaggle.com/c/contradictory-my-dear-watson/overview/frequently-asked-questions).

**A local CSV is not a confirmed Kaggle submission.** Kaggle execution,
submission version, team name, score, date and rank must be confirmed on the
platform. No existing group's declared final submission is changed here. Retain
the platform-generated CSV and score/version/ranking evidence, then obtain group
agreement on the declared final submission.

## Assessment scope

See `block1/results/RESULTS.md` and the executed notebook for measured results,
hyperparameters, runtime, per-class metrics, language counts, error analysis,
limitations and simple English defense notes. English dominates the data;
non-English validation counts are too small for strong language rankings.
Exact premise grouping does not eliminate all paraphrases or translations;
the complete similarity audit discloses remaining candidates.

Group members and Kaggle team identity are not independently confirmed and must
be added by the group before delivery. Both blocks have executed experiments;
Block 2's two BERTopic clustering pipelines and controlled comparison are linked
above. Group review and final assessment packaging remain. Both blocks must be uploaded to Virtual
Campus by **13 December 2026 before 23:59 Europe/Madrid**; a repository link alone
does not replace the notebook upload. Joint defense: 14–15 December.
