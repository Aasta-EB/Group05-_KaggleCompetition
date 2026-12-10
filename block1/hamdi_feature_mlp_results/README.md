# MLP with the original TF-IDF and POS features

The matched experiment keeps all 2,557 inputs from the Random Forest
pipeline. It evaluates a single ReLU hidden layer with 128 or 256 units,
two L2 settings and three epoch checkpoints. The 128-unit model with
alpha 0.01 and 12 epochs led the training-fold search. Later checkpoints
raised training accuracy while mean validation-fold accuracy declined.
The assessment explains the activation choice, the matched comparison
and the language and class results. [Block 1 assessment](../09_Block1_Team_Assessment.ipynb).

| Saved record | Purpose |
| --- | --- |
| plan.json and selection.json | Versions, seed, feature design and selected configuration. |
| cv_folds.csv, cv_feature_times.csv and cv_results.csv | Trial scores and runtimes by fold and checkpoint. |
| metrics.json, training_loss.csv and plots | Final scores, fitted architecture and learning behavior. |
| Class, language and prediction records | Confusions and individual decisions aligned by validation ID. |
