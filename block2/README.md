# Block 2 — topic modeling and predictive integration

This continues the verified Block 1 implementation on **Hamdi-Branch**, following
the official five-page assignment and reusing the audited feature code, original
split and selected classifier settings.

## Read and run

Start with [the assessment walkthrough](06_BERTopic_Block2_Assessment.ipynb).
It explains the data, topic discovery, classifier comparison and three real
validation disagreements in order. All six Colab code cells and their saved
outputs are retained. For the original Colab archive, open
[`05_BERTopic_Block2_Colab_Executed.ipynb`](05_BERTopic_Block2_Colab_Executed.ipynb).
`04_BERTopic_Block2.ipynb` retains the original local CPU execution.
`colab_results/` and `results/` retain their respective compact evidence. Large
local weights, embeddings and fitted models remain in the ignored
`artifacts/block2/` directory. `COLAB_REVIEW.md` records the actual cloud metrics
and differences from the local run.

Use the official competition CSVs in `data/`, with the exact original saved
`preprocessing/split_manifest.csv`. No external test labels or copied predictions
are inputs. The source validates the official file hashes and original IDs.

Local Windows setup from the repository root:

```powershell
python -m venv --system-site-packages artifacts/block2_env
& artifacts/block2_env/Scripts/python.exe -m pip install -r requirements-block2.txt
& artifacts/block2_env/Scripts/python.exe -m block2.experiment all
& artifacts/block2_env/Scripts/python.exe -m block2.reporting
& artifacts/block2_env/Scripts/python.exe -m block2.verify
```

On Linux/macOS, use `artifacts/block2_env/bin/python` instead. For a fresh rerun
use `--out artifacts/block2_fresh` on each command. Existing stages are reused
only under the frozen plan; the metric verifier checks retained predictions,
validation IDs, probabilities, matrices and topic counts. Recomputing model
training requires a fresh output directory.

Colab setup is included in the notebook: clone the pinned source revision,
create an isolated child environment, install dependencies, and upload the
official competition ZIP or CSV files when prompted. The setup generator uses
`virtualenv` because Colab may omit the standard library's `ensurepip`. CSVs
uploaded through the Files panel to `/content` are also accepted and copied into
the project data directory before source-hash validation. Public model weights need
Internet only for their initial download. CPU is sufficient. The notebook
exports compact outputs and explains how to download its executed `.ipynb`.
The Colab run has now completed all six code cells successfully, with fresh
embeddings, topics and classifier fits. Its baseline predictions match Block 1
exactly. Minor topic-assignment differences change some extended-model results;
both environments still show no accuracy/macro-F1 improvement from topics.

## Experiment design

- **Population:** all 9,667 training / 2,453 validation pairs, all 15 languages,
  exactly matching Block 1. Keeping the population fixed avoids a subset change
  being mistaken for a topic-feature effect. Class/language counts are retained.
- **Document:** concatenated pair with explicit premise/hypothesis markers.
  Exact unique training pairs fit topics once and map back to original rows.
  Repeated premises with different hypotheses remain; grouping separates premises
  across the original train/validation split.
- **Frozen embeddings:** public multilingual MiniLM, 384 dimensions, revision
  `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. No task fine-tuning by our group.
  The documented language list covers 14 of our 15 languages; Swahili is not
  listed. Prior NLI training/overlap cannot be ruled out. Actual sequence-length
  truncation is counted, not assumed absent.
- **Shared reduction:** train-only PCA, 50 components, randomized solver, seed 42.
  Both clusterers receive the same projected arrays. UMAP is optional and unused.
- **Clustering:** HDBSCAN (`min_cluster_size=45`, `min_samples=10`) versus K-means
  (`K=20`, `n_init=10`, seed 42). These are fixed exploratory settings, not selected
  from validation or Kaggle scores. The former detects density and outliers;
  the latter forces membership and requires a chosen number of clusters.
- **Representation:** identical train-only CountVectorizer and c-TF-IDF in both
  BERTopic pipelines. The simple Unicode word tokenizer has Chinese/Thai limits.
  A short fixed English stop list affects topic words only, not Block 1 features.
- **Controlled integration:** reuse unchanged Block 1 TF-IDF, pair and actual POS
  features with the same 240-tree Forest settings. Append only one-hot topic IDs.
  Topic IDs are categorical; K-means IDs are not probabilities. Outlier -1 is an
  explicit category. The baseline must reproduce Block 1 predictions exactly.
- **Metrics:** accuracy, macro-F1, per-class precision/recall/F1, confusion
  matrices, continuous-score one-vs-rest ROC, per-class and macro-AUROC, runtime.
  Both arms use identical examples. An improvement is not mandatory.

## File map

| File | Purpose |
| --- | --- |
| `04_BERTopic_Block2.ipynb` | Executable review and all retained outputs |
| `05_BERTopic_Block2_Colab_Executed.ipynb` | Actual executed Colab notebook with setup fixes and platform-specific results |
| `06_BERTopic_Block2_Assessment.ipynb` | Assessment walkthrough with the archived Colab code and results, with a guide to each stage |
| `experiment.py` | Frozen plan, embeddings, two topic pipelines, three classifier arms |
| `reporting.py` | Topic sizes, class/language heatmaps, errors and metric summary |
| `verify.py` | Independently recompute metrics and check counts/IDs |
| `test_design.py` | Check role direction and original comparison population |
| `build_notebook.py` | Rebuild notebook source without credentials |
| `build_assessment_notebook.py` | Regenerate the assessment walkthrough from the archived run |
| `TOPIC_DISCUSSION.md` | Interpret actual topics and their limitations after execution |
| `COLAB_REVIEW.md` | Colab results and comparison with the local execution |
| `results/` | Compact CSV/JSON/PNG/Markdown execution evidence |
| `colab_results/` | Actual cloud outputs, independent checks and screenshot proof |
| `../requirements-block2.txt` | Additional pinned dependencies |

## Rubric coverage and defense

| Requirement | Evidence |
| --- | --- |
| Defined corpus, document unit, duplicate policy and balance | Plan, language/class counts and notebook |
| Two BERTopic clusterers; common embeddings/settings | Frozen plan and `topic_comparison.csv` |
| Topic sizes, words, documents, outliers, at least two figures | Topic tables, representative documents and size/distribution/error figures |
| Discuss at least three topics or all if fewer emerge | `topic_inspection.json` and `TOPIC_DISCUSSION.md` |
| Relationship with NLI classes, errors and language | Train/validation count tables and validation error rates with sample counts |
| Controlled prediction comparison | Same saved split, NLP features, RF settings; one-hot topic extension |
| ROC/AUROC from scores, matrices, accuracy and macro-F1 | Per-arm probability CSVs, ROC plots, metric JSON and comparison table |
| Reproducibility and honest limitations | Versions, seed, source/model hashes, executed notebook and verification |

For the defense, explain each pipeline step and distinguish semantic content
from NLI labels. Inspect actual example pairs rather than naming a topic from one
word. Language association, small groups, frozen-pretraining overlap and the
previously viewed validation set limit conclusions. Appending columns changes
the RF sqrt sampling pool too, so differences are not a pure causal topic effect.
Block 2 does not automatically replace the separately documented Kaggle model.

In c-TF-IDF, the documents in each cluster are combined into a class document.
Term frequency is normalized within that cluster, then a cluster-level inverse
frequency weight emphasizes distinctive terms. These classes mean clusters,
not the three supervised NLI labels. HDBSCAN uses density and mutual-reachability
structure to extract stable groups; its two size/density parameters control
what qualifies as a cluster or noise. K-means alternates assigning points to
their nearest center and recomputing centers to reduce squared distance.

Sources: [BERTopic clustering](https://maartengr.github.io/BERTopic/getting_started/clustering/clustering.html),
[embedding model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2),
[documented language list](https://sbert.net/docs/sentence_transformer/pretrained_models.html#multilingual-models).
