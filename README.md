# Multilingual natural language inference and topic analysis

Group 05 · Machine Learning Techniques · UCLM

We classify premise–hypothesis pairs as entailment, neutral, or contradiction across 15 languages. In Block 1, we compare Random Forest and a multilayer perceptron on a shared validation split grouped by premise. In Block 2, we fit BERTopic with HDBSCAN and K-means and test whether adding topic features changes the MLP's validation performance.

## Team

- Işılay Yağmur Yeni
- Åsta Emilie Bergum
- Mina Özdoğan
- Ayça Görgülü
- Hamdi Alnaqeeb
- Beyza Nur Balota

## Submission

| File | Contents |
| --- | --- |
| [Final notebook](Group05_Natural_Language_Inference_and_Topic_Analysis.ipynb) | Both blocks, model comparisons, saved results, and instructions for rerunning the experiments |
| [submission.csv](submission.csv) | The official Kaggle predictions for all 5,195 test examples |
| [Kaggle evidence](Kaggle_Evidence.md) | Submission version, date, public score, leaderboard record, and reproduction evidence |

Our selected Kaggle entry uses the MLP with frozen LaBSE features and scored **58.113%** public accuracy. A separate rerun reproduced all **5,195 of 5,195** predictions by test ID.

[Open the final notebook in Colab](https://colab.research.google.com/github/Aasta-EB/Group05-_KaggleCompetition/blob/main/Group05_Natural_Language_Inference_and_Topic_Analysis.ipynb) to review the saved tables and plots. The notebook's **Reproduction** section explains how to rerun each block.
