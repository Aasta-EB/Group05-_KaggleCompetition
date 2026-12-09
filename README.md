# Group 05 · Machine Learning midterm

Start with the two executed notebooks. Each explains the choices beside the
cells and shows the results we use in the defense.

| File | What we explain |
| --- | --- |
| [Block 1 · Natural language inference](block1/09_Block1_Team_Assessment.ipynb) | How we turn premise–hypothesis pairs into features, tune each classifier on training folds, and compare predictions on the same validation examples. |
| [Block 2 · BERTopic and the Random Forest](block2/06_BERTopic_Block2_Assessment.ipynb) | How we build topics with two clustering methods, interpret them, then test whether the same forest benefits from the topic IDs. |
| [Exploratory analysis](01_data_loading_eda.ipynb) | The label and language counts, duplicates, text lengths, and the checks that informed the shared split. |
| [Kaggle entry and score](block1/KAGGLE_FINAL_EVIDENCE.md) | The version we recommend declaring, its exact score, submission time, rank and file hash. |

## Block 1

We compare the models on the same 2,453 validation pairs. I first compare the
Random Forest and MLP on my original 2,557 inputs. Then I replay Ayça's MLP
with her LaBSE representation. The experiment notebook shows the feature
pipelines, grouped search, fit times, class and language results, and errors
from actual pairs.

| Model | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: |
| Decision Tree | 53.12% | 51.69% |
| Original Random Forest | 54.67% | 54.18% |
| MLP on the original Forest features | 53.24% | 53.17% |
| Random Forest on Ayça's features | 57.40% | 56.91% |
| Ayça's MLP with LaBSE, replay of Kaggle settings | 61.52% | 61.33% |
| Mina's Random Forest with LaBSE, Colab | 57.89% | 57.42% |
| Mina's MLP with LaBSE, Colab | **61.76%** | **61.57%** |

The proposed Kaggle entry is Ayça's **MLP + LaBSE, version 379906921**.
It scored **58.113%** on Kaggle. Mina's entry received **58.036%**.
Her completed Colab notebook selects a 128-unit MLP with alpha 0.01
and 60.74% mean grouped CV accuracy. The saved aggregate outputs can be
reviewed with the split, trial scores and runtimes.
[Mina's Colab results](block1/mina_colab_results.json).

The MLP and forest share the sentence pairs and source features but use
different fitted representations. We compare complete pipelines. Mina's
confidence intervals use individual rows. Repeated premises can make
these intervals too narrow, so the assessment treats them as descriptive.

The Campus hand-in includes the exact competition CSV, a reading copy of the
saved Kaggle execution and Mina's executed Colab notebook with reading notes.

## Block 2

I keep the original 240-tree Random Forest, the NLP features and every example
fixed. I fit BERTopic on the training documents using frozen multilingual
MiniLM embeddings and the same PCA inputs for both clusterers. HDBSCAN
finds three topics and flags noise. K-means assigns every document to one of
20 groups. I fit the forest three times, first with the original features
and then with the HDBSCAN or K-means topic IDs added as categorical features.

| Colab validation features | Accuracy | Macro-F1 | Macro-AUROC |
| --- | ---: | ---: | ---: |
| Original NLP features | 54.67% | 54.18% | 0.7341 |
| Original + HDBSCAN topic ID | 54.50% | 54.04% | 0.7326 |
| Original + K-means topic ID | 54.30% | 53.83% | 0.7356 |

Neither topic variant improves accuracy or macro-F1. K-means improves
macro-AUROC slightly, which measures ranking from probabilities. The
notebook shows the topic words, representative examples, confusion matrices,
ROC plots, and time for each part of the Colab run.

## Reproduce the notebooks

The notebooks already have saved outputs. From the repository directory,
install the versions in [requirements-block1.txt](requirements-block1.txt)
and run `python -m block1.build_team_assessment` to regenerate the Block 1
report from the saved evidence.

For a new training run, download the official competition CSVs to `data/`.
The scripts use the saved split and seed 42. Install
[requirements-block2.txt](requirements-block2.txt) for a local topic run,
or use the setup cell in the executed Block 2 notebook. To run locally,
use `python -m block2.experiment all`, followed by
`python -m block2.reporting` and `python -m block2.verify`. The
[Ayça replay instructions](block1/ayca_mlp_replay_results/README.md)
explain how to retrieve the frozen features and use the exact package
versions for that run. [Official Kaggle data](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data).

## Campus hand-in

The verified roster lists Işılay Yağmur Yeni, Åsta Emilie Bergum,
Mina Özdoğan, Ayça Görgülü and Hamdi Alnaqeeb. The team reports a sixth
contributor. Add their full name before the final hand-in.

Upload the executed notebooks and supporting evidence together, including the
selected `submission.csv`, before **13 December 2026 at 23:59 Europe/Madrid**.
[Assignment instructions](https://campusvirtual.uclm.es/mod/resource/view.php?id=1259045) ·
[Campus upload](https://campusvirtual.uclm.es/mod/assign/view.php?id=1259046).
