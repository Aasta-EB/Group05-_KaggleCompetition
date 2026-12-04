# Block 1 final review — updated 4 December 2026

Team: **Group05!**. Kaggle account used for this run: **ham469897** (Hamdi
Alnaqeeb). Team membership is recorded from the live competition Team page in
`team_metadata.json`, not inferred from repository branch names.

## Official assignment checklist

The five-page `Integrated_Midterm_NLI_2026_2027.pdf` was reread on 3 December.

| Requirement | Verified evidence / status |
| --- | --- |
| Official data, mapping and schema | Original SHA-256 hashes, 12,120 labels / 5,195 test IDs / 15 languages; live Kaggle documentation confirms 0 entailment, 1 neutral, 2 contradiction and id/prediction |
| Preserve premise/hypothesis roles | Separate TF-IDF blocks; directional pair features; swapping-role tests pass |
| EDA | Original Ayça notebook preserved; missingness, duplicates, repeated premises, length, overlap, negation, numbers and class/language frequencies already executed |
| Conservative preprocessing | NFKC + whitespace, raw sentences retained; no mechanical stopword/negation/number removal; missing indicators and schema checks |
| Saved split and leakage checks | Original 9,667/2,453 IDs and three grouped folds retained; exact normalized premise overlap zero; complete all-script similarity audit rerun |
| Training-only learned transformations | TF-IDF/IDF, chi-square feature selection, SVD and SVM scaling fitted inside training folds only |
| Two supervised lecture algorithms | Decision Tree and Random Forest both trained and evaluated with real NLP features; Linear SVM is an additional explained comparison |
| Two predictive NLP techniques | Word/character TF-IDF plus English/Russian POS; fitted primary models have nonzero text and POS feature importance |
| Manageable tuning | Original 139 candidates / 417 fold fits plus a preregistered 30-candidate / 90-fit extension; all settings and fold results retained |
| Metrics and runtime | Accuracy, macro-F1, per-class precision/recall, confusion matrices, fit/predict times and package versions retained |
| Error/language discussion | Actual raw errors, language-level counts/metrics, limitations and oral-defense notes in executed notebooks/reports |
| Executable notebooks | Original notebooks and final review/offline deployment notebooks passed locally; new Kaggle version 2 also completed successfully in 122.5 seconds |
| Competition runtime | Live competition documentation still specifies a two-hour limit; offline runner enforces it |
| Kaggle generation and submission evidence | Version 2 generated all 5,195 predictions on Kaggle and was submitted successfully on 4 December; public accuracy 0.54687, rank 54 at observation. See refinement_results/kaggle_evidence.json and screenshot |
| Team identity / course administration | Five live Kaggle members confirmed; repository is accessible. Prior notification to the professor and the group's formally declared assessment submission cannot be inferred from code and require group confirmation |

## Why the final candidate changed

The earlier Random Forest tested only three configurations. The new bounded
extension varies tree count, leaf size, feature sampling, depth, criterion and
class weights, while keeping the same saved examples. It also tests an NLI
representation with shared word vocabulary, directional roles, absolute
differences/products, lexical cosine and new-word mass. This complete
representation changes the selected-feature budget too, so it is not an
isolated causal ablation of a single feature.

The best three-fold training-only CV score is **0.550534** for the legacy
selected representation with **240 trees, min_samples_leaf=2,
max_features=sqrt, bootstrap=True, seed=42**. The 120-tree incumbent scores
0.548050 on exactly the same folds; its original fold scores were reproduced
exactly as an anchor. The increase is small, not proof of statistical
significance or globally optimal accuracy. The interaction configurations and
Linear SVM did not win; they were not deployed just because they were new.

| Frozen finalist | Validation accuracy | Macro-F1 | Training accuracy |
| --- | ---: | ---: | ---: |
| Decision Tree | 0.531186 | 0.516860 | 0.533051 |
| Random Forest, 240 trees | 0.546678 | 0.541815 | 0.815455 |
| Linear SVM, C=0.25 | 0.513249 | 0.511628 | 0.751319 |

The new Forest correctly classifies six more of the 2,453 validation rows than
the 120-tree Forest. This does not justify claiming a major improvement. Its
training/validation gap remains substantial. Most frequent directed error is
contradiction predicted as entailment (270 examples), followed by neutral
predicted as entailment (243). Lexical similarity does not establish logical
entailment; paraphrase, scope and added temporal detail remain difficult.

The Decision Tree remains Hamdi's main classifier responsibility. Its selected
settings are entropy, depth 5, minimum leaf 30, minimum split 20,
max_features=0.5, balanced weights and ccp_alpha=0.0002. Its actual fitted tree
uses text and POS features. The unrestricted baseline memorized training
(100%) but reached only 44.64% validation accuracy.

Linear SVM is supplementary: it learns one-vs-rest hyperplanes using
regularized squared-hinge loss. C controls regularization; MaxAbs scaling is
learned on training only. It is not relied on to satisfy the two lecture-method
minimum, and it did not outperform the Forest here.

## Limits that must be defended honestly

- The validation partition was already reported and examined on 1 December.
  The new search uses training folds only and freezes finalists before the new
  comparison, but this is not a new independent blind holdout. No test score
  chooses these experimental changes.
- POS coverage is English/Russian, about 59.7% of training. Other languages
  receive explicit unavailable flags and zeros. This is partial multilingual
  grammar coverage, not a claim of POS support for all 15 languages.
- The repeated-premise grouping does not remove all translated or semantically
  related examples. A cosine threshold is diagnostic, not semantic proof.
- English dominates and non-English validation subsets are small. Report
  counts; do not make strong rankings from approximately 63–88 examples.
- Feature importances are impurity-based (absolute coefficients for SVM), are
  not causal, and can favor features with many possible split points.
- This study establishes the best measured configuration within its declared
  search, not the highest possible Kaggle accuracy. No external test labels,
  copied predictions, or previously published answers are used.

## Kaggle-specific problems found and fixed

Live inspection showed that this account has Internet disabled in notebooks
until phone verification, and Kaggle preloads NumPy 2.1.3 while the reviewed
model uses 2.4.4. The earlier online package-download setup was therefore not
sufficient for this account's actual platform state.

The new notebook uses a private input dataset containing official Linux
Python 3.13 wheels and frozen NLTK POS resources. It checks every resource
hash, installs pinned packages into a separate directory without network
access, then trains in a fresh child process. The parent notebook's preloaded
NumPy is never replaced. It checks the fixed validation IDs and asserts that
platform predictions match the locally reviewed model before refitting all
12,120 labels and generating all 5,195 test predictions. It never uses a local
submission as its prediction input. Model/source and runtime evidence are
saved with the platform output.

The first committed platform run failed before training because NLTK refused
POS resources in the mounted input directory. Version 2 copies only the
checksum-verified JSON files into a process-owned private directory; it does
not disable NLTK's protection. That version completed in **122.5 seconds**.
The model runner took 68.21 seconds, including the validation reproduction and
full-data refit. Both prediction hashes matched the local reviewed results.

The competition accepted version **378139537 (notebook version 2)** on
**4 December 2026** with **0.54687 public accuracy**, a new team best compared
with the earlier 0.47988. The live leaderboard placed Group05! **54th** when
checked. This is a platform result, distinct from 0.546678 validation accuracy
and 0.541815 validation macro-F1. No parameter was changed using this score.
The precise version link and screenshot are retained in
`refinement_results/kaggle_evidence.json`.

The resource bundle can be rebuilt with `python -m block1.build_offline_resources`.
The required private resource dataset is
`ham469897/uclm-block1-offline-runtime`. Its wheel/model checksums are retained
in `offline_resource_manifest.json`; no credentials or NLI predictions are in it.

## Ready baseline for Block 2

Reuse the same feature definitions and exact `preprocessing/split_manifest.csv`
IDs. Fit topic models and all learned transformations on the training partition
only. Refit the training-only classifier baseline or load its training-partition
model. Do not evaluate the full-data Kaggle model on validation: that model has
seen those labels. Compare with/without topic features on identical examples.
Keep the embedding model fixed while comparing the two clustering algorithms.
Topic identities are categorical, not numerical magnitudes. Topic improvement
is not required by the rubric.
