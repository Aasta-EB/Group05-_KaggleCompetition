# Group 05 · Machine Learning midterm

I’ve put the work in the order I’d explain it in the defense. Start with
Block 1, then open Block 2 to see what happened when I added topics to
Ayça's MLP + LaBSE. Both notebooks have their results and plots saved.

| File | What to look at |
| --- | --- |
| [Block 1 · Natural language inference](block1/09_Block1_Team_Assessment.ipynb) | How we turn premise–hypothesis pairs into features, tune each classifier on training folds, and compare predictions on the same validation examples. |
| [Block 2 · BERTopic and the MLP](block2/06_BERTopic_Block2_Assessment.ipynb) | How we build topics with two clustering methods and check whether topic IDs help our Kaggle model on the shared validation set. |
| [Exploratory analysis](01_data_loading_eda.ipynb) | The label and language counts, duplicates, text lengths, and the checks that informed the shared split. |
| [Kaggle entry and score](block1/KAGGLE_FINAL_EVIDENCE.md) | The version we recommend declaring, its exact score, submission time, rank and file hash. |

## Block 1

I wanted to know whether changing the classifier alone would help, so I
gave my Random Forest and MLP the same 2,557 input features and scored them
on the same 2,453 validation pairs. The forest did better in that comparison.
I also replayed Ayça’s MLP with her LaBSE features and added Mina’s Colab
results so we could compare all three approaches on the shared split. The
notebook shows the settings, fit times and examples each model got wrong.

| Model | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: |
| Decision Tree | 53.12% | 51.69% |
| Original Random Forest | 54.67% | 54.18% |
| MLP on the original Forest features | 53.24% | 53.17% |
| Random Forest on Ayça's features | 57.40% | 56.91% |
| Ayça's MLP with LaBSE, replay of Kaggle settings | 61.52% | 61.33% |
| Mina's Random Forest with LaBSE, Colab | 57.89% | 57.42% |
| Mina's MLP with LaBSE, Colab | **61.76%** | **61.57%** |

Mina’s MLP had the highest validation accuracy in this table. It used
128 hidden units and alpha 0.01 and averaged 60.74% accuracy across the
training folds. For the competition result, I’d use Ayça’s **MLP + LaBSE,
version 379906921**. It scored **58.113%** on Kaggle, and Mina’s entry
scored **58.036%**.
[Mina's Colab results](block1/mina_colab_results.json).

Mina’s forest and MLP start from the same input examples. Their feature
transformations differ, so I compare them as complete pipelines. Some rows
share a premise, which can make row-based confidence intervals too narrow.

The Campus hand-in includes the exact competition CSV, a reading copy of the
saved Kaggle execution and Mina's executed Colab notebook with reading notes.

## Block 2

I use Ayça's original MLP and LaBSE features and keep the same 2,453
validation examples. The topic models fit on the training documents in
Colab using frozen multilingual MiniLM embeddings and the same PCA inputs.
HDBSCAN finds three topics and flags noise. K-means assigns each document to
one of 20 groups. I train the MLP without topic features, with HDBSCAN
membership and with K-means membership.

| Model on shared validation | Accuracy | Macro-F1 | Macro-AUROC |
| --- | ---: | ---: | ---: |
| Original MLP + LaBSE | 61.52% | 61.33% | 0.7883 |
| MLP + LaBSE + HDBSCAN | 61.43% | 61.15% | 0.7890 |
| MLP + LaBSE + K-means | 61.52% | 61.21% | 0.7884 |

K-means tied the original model on accuracy and had a lower macro-F1.
HDBSCAN got two fewer pairs right and had the highest macro-AUROC by a small
margin. The original model's validation predictions match Block 1 exactly.
I would keep its existing Kaggle submission. The Block 2 notebook shows
the topic words, representative examples, where predictions changed,
confusion matrices, ROC plots and runtimes.

## Reproduce the notebooks

The notebooks already have saved outputs. From the repository directory,
install the versions in [requirements-block1.txt](requirements-block1.txt)
and run `python -m block1.build_team_assessment` to regenerate the Block 1
report from the saved evidence.

For fresh fits, download the official competition CSVs to `data/`. Use the
[Ayça replay instructions](block1/ayca_mlp_replay_results/README.md) to
retrieve the frozen features and set up the MLP environment. Run
`python -m block2.ayca_mlp_integration` to fit all three variants from the
saved Colab assignments. The outputs go to `artifacts/block2_mlp` by default.
Pass `--out block2/mlp_results` to update the files read by the report, then run
`python -m block2.build_mlp_assessment` in the notebook environment.

To rebuild topics from text, install
[requirements-block2.txt](requirements-block2.txt) in a separate environment.
Run `python -m block2.experiment embeddings` and
`python -m block2.experiment topics`. Pass `--topics artifacts/block2` to
the MLP command to use those new topic assignments. Both stages use the
saved split and seed 42. Platform differences can affect clustering, so
the assessment identifies the Colab assignments used in its measured fits.
[Official Kaggle data](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data).

## Campus hand-in

Our Group 05 contributors are Işılay Yağmur Yeni, Åsta Emilie Bergum,
Mina Özdoğan, Ayça Görgülü, Hamdi Alnaqeeb and Beyza Nur Balota.

Upload the executed notebooks and supporting evidence together, including the
selected `submission.csv`, before **13 December 2026 at 23:59 Europe/Madrid**.
[Assignment instructions](https://campusvirtual.uclm.es/mod/resource/view.php?id=1259045) ·
[Campus upload](https://campusvirtual.uclm.es/mod/assign/view.php?id=1259046).
