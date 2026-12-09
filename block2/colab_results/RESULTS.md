# Block 2 executed results

These are held-out validation results, not Kaggle scores. The execution environment is recorded in environment.json and the notebook. The Block 1 competition submission remains separately documented.

## Controlled design

All 9,667 training pairs and the same 2,453 validation pairs are reused. One topic document is a concatenated premise/hypothesis pair with explicit roles. Exact duplicate training documents are fitted once; original row counts are retained for classification and analysis. Repeated premises in different pairs remain; premise grouping prevents cross-split exact premise overlap.

A frozen 384-dimensional multilingual MiniLM encoder supplies embeddings. PCA is fitted on unique training embeddings only and retains 50 components. Both BERTopic pipelines receive the same projected arrays and the same vectorizer settings. Only clustering changes: density-based HDBSCAN versus fixed 20-cluster K-means. Topic words use c-TF-IDF; they describe content and do not define NLI classes.

The unchanged Block 1 TF-IDF/pair/POS representation is fitted on training only. The 240-tree Forest settings and seed remain fixed. Topic IDs are one-hot encoded using training categories; unseen IDs are ignored, and HDBSCAN outliers are an explicit category. No membership-probability assumption is made for K-means.

## Topic comparison

| algorithm   |   topic_count |   outlier_unique_training_fraction |   outlier_validation_fraction |   language_nmi_unique_training |   class_nmi_unique_training |   pca_seconds |   clustering_and_representation_seconds |   pca_explained_variance |
|:------------|--------------:|-----------------------------------:|------------------------------:|-------------------------------:|----------------------------:|--------------:|----------------------------------------:|-------------------------:|
| HDBSCAN     |             3 |                           0.851143 |                      0.875255 |                      0.031445  |                  0.00147918 |       2.42505 |                                 20.0974 |                 0.618669 |
| KMeans      |            20 |                           0        |                      0        |                      0.0595992 |                  0.00181834 |       2.42505 |                                  1.8632 |                 0.618669 |

Language NMI measures association with language; class NMI is a descriptive association, not evidence that topics are NLI labels. Inspect the language heatmaps and their row counts before assigning semantic names. HDBSCAN may identify outliers; K-means forces all training documents into a cluster.

## Predictive integration

| experiment   |   accuracy |   macro_f1 |   macro_auroc |   fit_predict_seconds |   shared_feature_seconds |   feature_count |   topic_importance |
|:-------------|-----------:|-----------:|--------------:|----------------------:|-------------------------:|----------------:|-------------------:|
| baseline     |   0.546678 |   0.541815 |      0.734058 |               9.36193 |                  25.3755 |            2557 |         0          |
| HDBSCAN      |   0.545047 |   0.540434 |      0.732636 |               8.61352 |                  25.3755 |            2561 |         0.00534988 |
| KMeans       |   0.543009 |   0.538347 |      0.735571 |              10.6262  |                  25.3755 |            2577 |         0.0290311  |

Classifier timings exclude shared feature extraction and embedding/topic preparation; these separate costs are recorded in the execution JSON files. Adding columns also changes the Forest’s sqrt feature-sampling pool, so the comparison measures the complete feature extension, not a pure causal topic effect.

ROC uses the three continuous predict_proba columns in class order 0 entailment / 1 neutral / 2 contradiction. Per-class AUROC is retained in each *_auroc.json; macro-AUROC is the unweighted mean. Confusion matrices, per-class precision/recall/F1 and ROC plots are retained for all three arms.

## Interpretation evidence

topic_inspection.json retains the three largest non-outlier topics for each method: actual top words, documents, language counts and class counts. The companion TOPIC_DISCUSSION.md adds human-reviewed interpretations. Topic/error tables include all groups, even those too small for strong conclusions.

## Limitations and oral defense

- The multilingual encoder is pretrained, not trained by our group. Its paraphrase/NLI ancestry and possible overlap with public competition data cannot be excluded. There is no task fine-tuning here, and no external test answers are used.
- The encoder has a sequence-length limit; the actual truncation count is recorded in embedding_execution.json. Long pairs may lose content.
- A simple Unicode word tokenizer does not segment Chinese/Thai linguistically. The short fixed English stop list affects topic display only and can leave function words in other languages; topic names must be interpreted cautiously.
- The model documentation lists 50+ languages, covering 14 of this corpus's 15 language codes; Swahili is not listed. Swahili remains in both comparison arms for consistency, but its embedding quality is unsupported and must not be assumed equal. Inspect the language distributions rather than claiming universal support.
- English dominates. Language association, small validation-topic groups and impurity-based importances limit causal conclusions.
- This is the previously viewed Block 1 holdout, not a new independent test set. No topic hyperparameters are changed using these validation results or the leaderboard.
- Improvement is not required by the assignment. A supported negative result is retained; the Kaggle model is not silently replaced.

Explain: embeddings map texts to vectors; PCA compresses the training geometry; HDBSCAN finds dense regions and noise; K-means minimizes within-cluster squared distance for a chosen K; c-TF-IDF finds distinctive words after grouping documents. Then explain why train-only fitting and a common baseline matter.

Sources: [BERTopic clustering](https://maartengr.github.io/BERTopic/getting_started/clustering/clustering.html), [embedding model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
