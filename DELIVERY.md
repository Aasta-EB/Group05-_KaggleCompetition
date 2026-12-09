# Group 05 · Machine Learning midterm

## What to open

| File | What we explain in the defense |
| --- | --- |
| [Block 1 assessment notebook](block1/09_Block1_Team_Assessment.ipynb) | How we prepare the same sentence pairs, choose settings on the training folds and compare the models on the same validation examples. Includes class and language results and examples of mistakes. |
| [Block 2 assessment notebook](block2/06_BERTopic_Block2_Assessment.ipynb) | What each BERTopic variant finds, how we explain its topics, and what changes when we give the same Random Forest the topic IDs. Includes the saved Colab outputs and plots. |
| [MLP defense notes](block1/MLP_DEFENSE_NOTES.md) | What each layer learns, how many inputs it receives, how we select the settings and what the fitted networks actually did. |
| [Kaggle evidence](block1/KAGGLE_FINAL_EVIDENCE.md) and [rubric review](block1/FINAL_REVIEW.md) | The exact submitted version, date, public score and course snapshot, alongside the assignment requirements. |

The assessment notebooks already contain their executed outputs. To update the
Block 1 report, start in a checkout of the [Hamdi branch](https://github.com/Aasta-EB/Group05-_KaggleCompetition/tree/Hamdi-Branch),
install `requirements-block1.txt`, and run
`python -m block1.build_team_assessment`. In Colab we first clone the branch
and change the working directory to that checkout. To retrain, download the
[official competition data](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)
after accepting the rules. Put `train.csv`, `test.csv` and
`sample_submission.csv` in `data/`. We use seed 42. The scripts record the
package versions and fit times. The Ayça replay uses the separate versions and
original caches explained in its [run README](block1/ayca_mlp_replay_results/README.md).
The [Block 2 instructions](block2/README.md) cover the Colab setup and rerun.

## Our model comparison

We kept the same 2,453 validation IDs for the main comparisons. The original
Forest and the new MLP see the same 2,557 inputs. The forest scores 54.67% and
the MLP scores 53.24%. The MLP replay with Ayça's features and submitted
settings scores 61.52% on these same examples. This comparison includes a
change in representation. We also ran the forest with Ayça's features to see
how those inputs work with the same forest settings. That run scores 57.40%
locally and 53.012% on Kaggle.

The recommended declaration is the team's existing **Ayça MLP + LaBSE,
version 379906921**, with **58.113%** on Kaggle. Mina's MLP + LaBSE reaches
**58.036%** under her own setup. We use the original RF240 as the controlled
comparison for Block 2. Adding either topic feature lowered accuracy and
macro-F1 in that comparison. K-means slightly increased macro-AUROC, which
uses the predicted probabilities. This helps us explain why the result depends
on the metric we look at.

## What goes together in the Campus upload

The two executed assessment notebooks, supporting results and scripts, the
selected `submission.csv` from the exact Kaggle version, and its score
evidence go together. Keep the original Kaggle notebook as competition
evidence, with the historical `submit` settings intact. The new validation
replay is a separate experiment. See the [official instructions](https://campusvirtual.uclm.es/mod/resource/view.php?id=1259045)
and [final Campus upload](https://campusvirtual.uclm.es/mod/assign/view.php?id=1259046).
The upload form allows up to 20 files, each up to 20 MB.

Group 05 reports six contributors. The current platform lists Işılay Yağmur
Yeni, Åsta Emilie Bergum, Mina Özdoğan, Ayça Görgülü and Hamdi Alnaqeeb.
Add the sixth contributor's full name to the hand-in roster and confirm
course-group registration before submitting. One person can upload the complete
package by **13 December 2026 at 23:59 Europe/Madrid** after the group confirms
the exact Kaggle entry. The oral defense is scheduled for 14–15 December.
