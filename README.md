# Group 05 — UCLM multilingual NLI

Machine Learning 2026/2027 · Contradictory, My Dear Watson.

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

[Open Block 1 in Colab](https://colab.research.google.com/github/Aasta-EB/Group05-_KaggleCompetition/blob/Hamdi-DecisionTree-Block1/block1/02_DecisionTree_Block1.ipynb)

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
be added by the group before delivery. This implements **Block 1**. Block 2 still
requires two BERTopic clustering pipelines and the controlled topic-feature
comparison on the same saved split. Both blocks must be uploaded to Virtual
Campus by **13 December 2026 before 23:59 Europe/Madrid**; a repository link alone
does not replace the notebook upload. Joint defense: 14–15 December.
