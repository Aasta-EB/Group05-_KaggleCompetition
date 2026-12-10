# Natural language inference and topic analysis

Group 05 · Machine Learning Techniques · UCLM

The project evaluates multilingual premise–hypothesis classification and
tests whether the topic of a sentence pair helps the selected classifier.
The executed notebooks contain the comparisons, figures, error analysis and
reproduction details. The sequence below follows the work from data checks
to the final topic experiment.

| Stage | Notebook or evidence | Decision |
| --- | --- | --- |
| 1. Explore the data | [Exploratory analysis](01_data_loading_eda.ipynb) | Repeated premises motivated a grouped split. Length, overlap and negation informed the feature design. |
| 2. Establish the split | [Preprocessing notebook](preprocessing/01_NLI_Preprocessing.ipynb) | Saved one set of training and validation IDs for all comparisons. |
| 3. Establish a supervised baseline | [Executed Block 1 baseline](block1/evidence/04_Final_Block1_Review.ipynb) | Grouped cross-validation selected the Random Forest settings. |
| 4. Compare representations and classifiers | [Block 1 assessment](block1/09_Block1_Team_Assessment.ipynb) · [Executed feature transfer](block1/evidence/08_Kaggle_RF_Ayca_Executed.ipynb) · [Block 1 file guide](block1/README.md) | Matched lexical features isolate the classifier change. The LaBSE runs test a separate representation. |
| 5. Document the competition entry | [Kaggle submission and score](block1/KAGGLE_FINAL_EVIDENCE.md) | The MLP + LaBSE entry scored 58.113%. |
| 6. Explore topics in Colab | [Executed topic notebook](block2/evidence/05_BERTopic_Block2_Colab_Executed.ipynb) | HDBSCAN and K-means were fitted on the same training documents. The saved run used the earlier forest comparison. |
| 7. Test topics with the submission model | [Block 2 assessment](block2/06_BERTopic_Block2_Assessment.ipynb) · [Block 2 file guide](block2/README.md) | The MLP + LaBSE tied the K-means variant on accuracy and had the highest macro-F1 of the three variants. |

## Group information

Işılay Yağmur Yeni, Åsta Emilie Bergum, Mina Özdoğan, Ayça Görgülü,
Hamdi Alnaqeeb and Beyza Nur Balota.
