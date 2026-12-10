# Block 2 · Topic analysis and predictive integration

The topic run compares HDBSCAN and K-means on the same training-only MiniLM
and PCA representation. The first Colab run paired these topics with the
original forest. The final experiment reuses the saved topic memberships
and tests their effect on the MLP + LaBSE competition model on the same
2,453 validation rows.

| Evidence | What it records |
| --- | --- |
| [Executed Colab run](evidence/05_BERTopic_Block2_Colab_Executed.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aasta-EB/Group05-_KaggleCompetition/blob/Delivery-Final/block2/evidence/05_BERTopic_Block2_Colab_Executed.ipynb) | The original topic fit, environment, counts, plots and earlier forest comparison. |
| [Assessment notebook](06_BERTopic_Block2_Assessment.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aasta-EB/Group05-_KaggleCompetition/blob/Delivery-Final/block2/06_BERTopic_Block2_Assessment.ipynb) | Topic coverage, representative documents, language and class distributions, the final MLP comparison, confusion matrices, ROC curves and changes in errors. |
| [colab_results](colab_results) | Parameters, environment, topic words, representative pairs and counts. The compact assignment table connects topic membership to each train or validation ID. |
| [mlp_results](mlp_results) | Results for the three final MLP variants. The metrics include model settings, fit times and per-class AUROC. The prediction table stores holdout labels, decisions and probabilities used to reproduce the plots. |
| [Block 2 dependencies](../requirements-block2.txt) | Package versions for regenerating topic assignments from the official data. The assessment also records the separate classifier environment. |

The original MLP and the K-means variant each classified 1,509 validation
pairs correctly. HDBSCAN classified 1,507 correctly. The original model had
the best macro-F1, which supports the existing competition entry.
