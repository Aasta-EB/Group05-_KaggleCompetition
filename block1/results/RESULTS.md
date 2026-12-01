# Executed Block 1 results

All figures below come from executed experiments. Finalists and the submission model were frozen by training-only grouped CV before validation evaluation.

Fixed split: 9,667 training / 2,453 validation; seed 42. Three grouped CV folds. 139 candidates. Source and split hashes are in data_quality.json.

| Experiment | Accuracy | Macro-F1 | Train accuracy | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| RF_selected_pos_0 | 0.5442 | 0.5399 | 0.8098 | 27.0 |
| DT_svd_pos_12 | 0.5442 | 0.5303 | 0.5350 | 27.2 |
| DT_char_pos_12 | 0.5422 | 0.5268 | 0.5346 | 25.7 |
| DT_combined_pos_12 | 0.5418 | 0.5264 | 0.5349 | 30.2 |
| DT_numeric_pos_12 | 0.5418 | 0.5322 | 0.5415 | 3.5 |
| DT_word_pos_4 | 0.5397 | 0.5328 | 0.5353 | 7.1 |
| DT_combined_noPOS_15 | 0.5381 | 0.5243 | 0.5606 | 27.9 |
| DT_numeric_noPOS_15 | 0.5361 | 0.5282 | 0.5492 | 2.8 |
| DT_selected_pos_4 | 0.5312 | 0.5169 | 0.5331 | 23.5 |
| DT_combined_pos_0 | 0.4464 | 0.4456 | 1.0000 | 83.3 |
| Dummy_majority | 0.3490 | 0.1725 | 0.3434 | 3.0 |

**Submission model selected by inner CV:** `RF_selected_pos_0`.
**Best rubric-compliant Decision Tree by inner CV:** `DT_selected_pos_4`.
**Best Random Forest by inner CV:** `RF_selected_pos_0`.

Current local execution: 3124.5 seconds. Runtime includes feature construction, grouped search, evaluation, and full-data refit; package downloads are excluded.

## Model selection and interpretation

Each Decision Tree representation tests 17 predetermined candidates (including a genuine unconstrained baseline). The Random Forest tests three candidates. Selection maximizes mean grouped-CV accuracy, then macro-F1. Search spans criterion, depth, split/leaf size, feature subsampling, class weights and ccp_alpha. Entropy is tested alongside Gini; log_loss is equivalent to entropy for this estimator and is not redundantly searched.

Word/character n-grams are represented separately for premise and hypothesis. Direct sparse, chi-square selected and 64-component SVD text features are compared. Pair lengths, overlap, negation, numbers, language one-hot and supported POS families are appended. Trees need no scaling. Every learned transform, including chi-square selection, is fitted separately inside its training fold.

The CSV matched_pos_ablation.csv compares POS/no-POS combined features under each identical tree parameter setting and fold allocation. It measures incremental predictive utility; a negative result remains valid. Numeric-only models are diagnostic and cannot satisfy the n-gram requirement on their own.

Mean POS-minus-no-POS CV accuracy across the 17 matched settings: +0.0026. This average across settings is descriptive, not a significance test.

The train/validation gap reveals overfitting. Shallow trees, minimum leaf counts and pruning constrain complexity; overly aggressive regularization can underfit. Random search is bounded and does not establish a globally optimal tree. Random parameter combinations do not isolate the causal effect of pruning or class weights.

SVD results are retained for comparison, but SVD is excluded from deployment selection because its first-fold feature build took 826.69 seconds. Later folds were faster; the outlier does not prove that SVD is always slow. Selected sparse text offers a more predictable implementation here. The completed CV folds were preserved across an interruption and only missing fits were resumed before any validation evaluation.

Accuracy weights every example equally. Macro-F1 weights each class equally, so it penalizes poor neutral/contradiction recall even when the most frequent class is predicted well. Class frequencies are close but not identical. Per-class reports, not accuracy alone, establish whether this trade-off occurred.

## Errors and language limitations

### DT_selected_pos_4

Most frequent directed error: **contradiction → entailment**, 340 examples.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| entailment | 0.4920 | 0.7500 | 0.5942 | 856 |
| neutral | 0.5006 | 0.5045 | 0.5026 | 779 |
| contradiction | 0.7383 | 0.3276 | 0.4539 | 818 |

Actual errors (fixed first English example per directed confusion):

- ID `9832b523a0`; true=1, predicted=2. Premise: because i always had to do it and so i just pay someone else to do it and they do the they do the cutting they fertilize they um edge and um i think this year i'm going to have some landscaping put in Hypothesis: I have never developed a love for gardening. 
- ID `b3c705a914`; true=0, predicted=1. Premise: To their good fortune, he's proving them right. Hypothesis: He is showing that they were correct.
- ID `80f6ac92a4`; true=2, predicted=0. Premise: We need to look at the implications that these differing roles have for a range of issues, such as SES core competencies, performance standards, recruitment sources, mobility, and training and development programs. Hypothesis: We can completely ignore the implications of the roles on mobility.
- ID `a14e13370f`; true=0, predicted=2. Premise: Though the two cities remained unlinked by rail, this was about to change quickly. Hypothesis: The two cities did not have a railway between them.
- ID `e0620a1cf3`; true=1, predicted=0. Premise: This historically renowned freshwater lake, known both as the Sea of Galilee and Lake Kinneret (meaning a harp, after its shape), is just 58 km (36 miles) in circumference. Hypothesis: The Sea of Galilee has also been known as Lake Kinneret for hundreds of years.
- ID `75d19cb0b4`; true=2, predicted=1. Premise: because i i mean i don't know it's just something i think something we need Hypothesis: I think we could do without it, but it would change our quality of life greatly.

Inspection-based explanations (hypotheses about the failure mechanism, not proven causal attributions):

- `b3c705a914`: “proving them right” and “showing that they were correct” are paraphrases. Token and count features do not represent that equivalence directly.
- `a14e13370f`: The premise says the cities remained unlinked by rail, which supports the negated hypothesis. The cue lexicon misses the negative meaning of “unlinked”; this illustrates why a hypothesis-only negation cue can mislead.
- `e0620a1cf3`: The hypothesis adds “for hundreds of years”, an unsupported duration. Shared names and strong overlap do not entail that new temporal claim.
- `80f6ac92a4`: “We need to look at” conflicts with “completely ignore”. This contrast is carried by meaning rather than a simple explicit “not” marker.
- `9832b523a0`: Paying someone for gardening does not establish a lifelong attitude toward gardening. The word “never” is a strong dataset cue, but it does not by itself make this neutral hypothesis a contradiction.

| Language | n | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| English | 1399 | 0.5318 | 0.5080 |
| French | 88 | 0.5455 | 0.5452 |
| Arabic | 87 | 0.5977 | 0.5972 |
| Bulgarian | 80 | 0.6375 | 0.6060 |
| Turkish | 80 | 0.4875 | 0.4704 |
| Urdu | 79 | 0.4937 | 0.4967 |
| Swahili | 78 | 0.4359 | 0.3951 |
| Vietnamese | 76 | 0.5658 | 0.5741 |
| German | 75 | 0.4800 | 0.4691 |
| Thai | 73 | 0.5342 | 0.4424 |
| Chinese | 72 | 0.5694 | 0.5803 |
| Russian | 72 | 0.4583 | 0.4504 |
| Spanish | 66 | 0.5606 | 0.5175 |
| Hindi | 65 | 0.4769 | 0.4704 |
| Greek | 63 | 0.5714 | 0.5566 |
### RF_selected_pos_0

Most frequent directed error: **contradiction → entailment**, 266 examples.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| entailment | 0.5243 | 0.6682 | 0.5876 | 856 |
| neutral | 0.5077 | 0.5096 | 0.5086 | 779 |
| contradiction | 0.6310 | 0.4474 | 0.5236 | 818 |

Actual errors (fixed first English example per directed confusion):

- ID `9832b523a0`; true=1, predicted=2. Premise: because i always had to do it and so i just pay someone else to do it and they do the they do the cutting they fertilize they um edge and um i think this year i'm going to have some landscaping put in Hypothesis: I have never developed a love for gardening. 
- ID `716eeeea2a`; true=0, predicted=2. Premise: okay and and i think we just hang up i don't think we have to do anything else Hypothesis: That's it, we just hang up, right? 
- ID `b3c705a914`; true=0, predicted=1. Premise: To their good fortune, he's proving them right. Hypothesis: He is showing that they were correct.
- ID `80f6ac92a4`; true=2, predicted=0. Premise: We need to look at the implications that these differing roles have for a range of issues, such as SES core competencies, performance standards, recruitment sources, mobility, and training and development programs. Hypothesis: We can completely ignore the implications of the roles on mobility.
- ID `75d19cb0b4`; true=2, predicted=1. Premise: because i i mean i don't know it's just something i think something we need Hypothesis: I think we could do without it, but it would change our quality of life greatly.
- ID `bbbb856251`; true=1, predicted=0. Premise: Melatonin Hypothesis: It contains melatonin. 

| Language | n | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| English | 1399 | 0.5640 | 0.5569 |
| French | 88 | 0.5227 | 0.5235 |
| Arabic | 87 | 0.5747 | 0.5699 |
| Bulgarian | 80 | 0.6000 | 0.5774 |
| Turkish | 80 | 0.4750 | 0.4751 |
| Urdu | 79 | 0.4810 | 0.4737 |
| Swahili | 78 | 0.5256 | 0.5232 |
| Vietnamese | 76 | 0.6053 | 0.6110 |
| German | 75 | 0.4667 | 0.4628 |
| Thai | 73 | 0.4110 | 0.4052 |
| Chinese | 72 | 0.5972 | 0.6032 |
| Russian | 72 | 0.4583 | 0.4541 |
| Spanish | 66 | 0.4848 | 0.4813 |
| Hindi | 65 | 0.4923 | 0.4904 |
| Greek | 63 | 0.5397 | 0.5337 |

Lexical overlap and negation are imperfect cues: high overlap can coexist with a changed subject, number, time or scope; new detail can be neutral rather than contradiction. Sparse n-grams and coarse POS counts do not model compositional logic or world knowledge. Read the actual examples above before attributing an individual error to a cue. Word boundaries are heuristic (especially for Indic scripts, Chinese and Thai); character n-grams help but vocabulary caps can still favor English. NFKC can change compatibility characters, which is why the original text is retained.

POS training coverage is 59.7% (English/Russian); the remaining 13 languages are masked explicitly. This limits multilingual syntactic information. English dominates the dataset. Non-English validation subsets are small (see counts); row-level Wilson intervals in language CSVs are descriptive and ignore within-premise correlation. Do not rank language quality confidently from these subsets.

The complete character-similarity audit flags 0 unique validation premise at cosine ≥0.95. Exact normalized premise overlap is zero; translated or semantically related premises can remain. The official test contains reused training premises, so unseen-premise validation and leaderboard accuracy measure somewhat different conditions.

## Competition evidence

submission.csv is generated by a full-labeled-data refit of the CV-selected model and checked against all 5,195 official test IDs. This is a local artifact until regenerated inside a Kaggle Notebook. No Kaggle score, ranking, submitted version or date has been confirmed. Browser access timed out and no local Kaggle credentials were available. No existing group final submission was altered.

## Simple English defense notes

- Decision Tree was my assigned classifier. It is interpretable and supports nonlinear interactions between text and linguistic features.
- A tree asks a sequence of feature-threshold questions. Each split reduces class impurity, and a leaf predicts a class from its training examples.
- We reused the saved split and kept all examples with the same normalized premise together. This tests unseen premises and keeps group comparisons fair.
- TF-IDF represents word and character patterns. POS represents grammatical distributions. Premise and hypothesis have separate feature blocks because the relation is directional.
- We tuned parameters using three grouped folds inside training. Validation was reserved for one frozen comparison, and we did not use test labels.
- Depth limits, minimum leaf sizes and cost-complexity pruning reduce overfitting. The unconstrained baseline shows why training accuracy alone is misleading.
- Accuracy measures correct predictions; macro-F1 checks that all three classes are treated well. We report both and examine real errors.
- Improvements could include verified POS coverage for more languages, better pair interactions and a larger nested evaluation. Multilingual contextual embeddings could help, but their training history and computational cost must be disclosed.

## Final delivery still requiring the group

Run the standalone notebook in Kaggle, confirm the platform runtime, submit from that notebook output, retain score/version/date/ranking evidence, and explicitly declare the final group submission. Add the group member list and Kaggle team identity once independently confirmed. Complete Block 2 and upload both blocks together to Campus by 13 December 2026 before 23:59 Europe/Madrid.
