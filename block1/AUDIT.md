# Repository and assignment audit — 1 December 2026

## Evidence and preserved work

The official five-page assignment was read from the valid local iCloud Drive
copy of `Integrated_Midterm_NLI_2026_2027.pdf`. The Downloads copy is an HTML
authentication response and was not used. Neither file is committed.

Branch snapshots inspected in full, including notebook source and saved outputs:

| Branch | Commit | Findings |
| --- | --- | --- |
| main | bec2c8371ad4621cd8c778764508f70349823d52 | EDA notebook; saved outputs exist although execution counts are null. No confirmed competition score. |
| Ayça-Branch | 9b823ea2383ebea92861efc4d20d573f9dd4a107 | 20 cells; executed loading, class/language frequencies, missing/duplicate checks, repeated premises, text lengths, lexical overlap, multilingual negation and number analysis. No fitted predictive classifier or saved validation split. |
| Hamdi-Branch | 1b096d6462f8b26b370482fc6437088e5031900a | Executed conservative normalization, raw-text preservation and grouped split; exports 9,667/2,453/5,195 rows. Optional Random Forest and Naive Bayes training explicitly disabled. POS prototype English only. |
| Åsta-Branch | 317ded9e8358d211c2740583fa35079591295f2a | Numeric/language Decision Tree baseline, grouped 9,715/2,405 split, baseline accuracy 0.413721. Search is fitted on **all X/y**, so its refitted best estimator has seen validation rows; later 0.462786 is not a held-out validation score. No TF-IDF/POS in classifier. |
| Işılay-Branch | 595cd0578b350c8543c8e7d5c5b82e21c46c3351 | Good training-only word/character TF-IDF and separate roles; proposes POS pair distributions. Saved Stanza download fails with UnknownLanguageError for `sw`. Later cells unexecuted; final hstack omits POS and refers to undefined NUM_train_scaled. Numeric feature function duplicated. Not executable top to bottom. |
| Ilda-Branch / Mina-Branch | e821773c71c00fd9d3a72d2f2b58b626ad3d2d58 | Same branch tip; outside the requested classifier/NLP starting points. |

Open PR [#1](https://github.com/Aasta-EB/Group05-_KaggleCompetition/pull/1)
contains Hamdi's preprocessing only and was not modified or merged.
No other PR was returned by the repository-wide PR search during audit.

Ayça's nonsignificant language-by-label chi-square result (p≈0.23) does not
prove independence; it means that this test did not establish an association.
The new split assessment therefore reports observed class/language share
differences directly. Her punctuation-removing normalization is treated as an
exploratory overlap view, not as the model's sentence-cleaning procedure.

## Reuse and implementation decisions

The implementation branch starts directly at Ayça's commit. Her original
`01_data_loading_eda.ipynb` is preserved byte for byte. Hamdi's complete
`preprocessing/` directory is imported unchanged. New code extends the EDA's
overlap, number and negation feature ideas rather than rewriting the EDA.
The original main-branch `MLgroup05!.ipynb` is also restored unchanged, because
Ayça's branch did not contain it; the PR must not remove that shared notebook.

The shared split is reproduced from official source order with GroupShuffleSplit,
NFKC + whitespace normalization and casefolded premise groups, seed 42. The saved
IDs are authoritative. Grouping by raw/HTML-unescaped premises, as in Åsta's work,
produces a different split; that is not a fair comparison with this work.

Only exact normalized premises are guaranteed disjoint. A training-fitted
character similarity audit examines **all unique validation premises**, extending
the previous 200-row sample. Near duplicates are disclosed, not removed after
examining results. Translations and paraphrases can remain across partitions.
No claim of complete semantic decontamination is made.
The original capped-vocabulary audit gave cosine 1.0 to an unrelated Chinese
pair because it retained too few informative script features. The new audit
uses fixed all-script character hashing with training-only IDF and reports
direct trigram Jaccard as an additional diagnostic; hash collisions remain
possible, and cosine alone is not proof of duplicate content.

The frozen external NLTK English and Russian POS taggers are used for their
supported languages, with seven coarse tag families per role, absolute
differences, and an availability flag. Other languages have zeros plus the flag.
This is partial multilingual coverage, not universal POS. Swahili is not silently
fed to an unrelated model. Training coverage is measured in data_quality.json.
These are pretrained POS models, not pretrained NLI models; no external NLI labels
or predictions are imported. Tagger error and domain mismatch remain possible.

## Official Block 1 rubric mapping

| Requirement | Implementation / evidence |
| --- | --- |
| EDA, preprocessing and relationships (6/30) | Original executed Ayça notebook; imported preprocessing; data_quality.json; complete near-duplicate audit |
| N-grams plus POS/NER in prediction (8/30) | PairFeatures; separate premise/hypothesis word (1,2) and char (3,5) TF-IDF; actual POS blocks; model importance and POS ablations |
| Two algorithms and manageable tuning (8/30) | DecisionTreeClassifier and RandomForestClassifier; three grouped training folds; fixed search before validation |
| Reproducibility, metrics and discussion (8/30) | Saved split/fold IDs, source hashes, package versions, reports, confusion matrices, language counts, error examples and executed notebook |
| Competition component | Standalone Kaggle notebook and locally verified CSV; actual Kaggle execution/submission and score require account access and are reported separately |

Accuracy selects candidates inside grouped CV because it is the competition
metric; macro-F1 breaks ties and diagnoses class trade-offs. Validation is used
once for the frozen comparison table, not to revise search settings. Diagnostic
numeric/no-POS ablations are not eligible as the final rubric-compliant model.
Block 2 is intentionally outside this implementation; its topics must reuse
these exact split IDs later. Both blocks are due together on 13 December 2026
before 23:59 Europe/Madrid; the repository alone does not replace Campus upload.

## Primary documentation checked

- [Kaggle competition FAQ / evaluation and code requirements](https://www.kaggle.com/c/contradictory-my-dear-watson/overview/frequently-asked-questions): label mapping 0/1/2, accuracy, 5,195 predictions, id/prediction schema, notebook output requirement, published two-hour session limit. Retrieved 1 December 2026. Recheck before final submission.
- [NLTK perceptron tagger](https://www.nltk.org/api/nltk.tag.perceptron.html): frozen pretrained tagging; local English/Russian smoke checks succeeded.
- [Stanza available models](https://stanfordnlp.github.io/stanza/available_models.html): language-specific model support must be checked, not assumed for every dataset code.

Existing group Kaggle notebook version, score, team name, ranking and declared
final submission are **unconfirmed**. No Kaggle credentials are available in the
local environment or standard credential directory. No submission is replaced.
