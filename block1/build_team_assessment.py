"""Build the Block 1 walkthrough from recorded experiments.

Run from the repository root with python -m block1.build_team_assessment.
The notebook reads prediction files. The individual runners train the models.
"""

from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "block1/09_Block1_Team_Assessment.ipynb"


def build():
    cells = []

    def explain(text):
        cells.append(nbformat.v4.new_markdown_cell(dedent(text).strip()))

    def show(code):
        cells.append(nbformat.v4.new_code_cell(dedent(code).strip()))

    explain("""
        # Group 05 · Block 1 · Multilingual natural language inference

        For every example we get two sentences. The **premise** is the statement
        we start from. The **hypothesis** is the statement we have to judge. If
        the premise is “A child is playing in a park,” then “Someone is playing”
        follows (entailment), “The park is in Toledo” adds a detail we cannot
        tell (neutral), and “Nobody is playing” conflicts (contradiction).
        The official label codes are 0, 1 and 2, respectively.

        I use our original Random Forest as a reference throughout. First I put
        an MLP on the same features to see what changes when we change the
        classifier. Then I look at the MLP that used Ayça’s representation and
        had the strongest competition result. In Block 2 we go back to the
        original forest so we can measure the effect of adding topic features.

        The results below come from executed experiments. The saved outputs
        are visible on GitHub or in Colab. To rerun the report, open it in a
        checkout of the [team repository](https://github.com/Aasta-EB/Group05-_KaggleCompetition/tree/codex/group05-final-delivery),
        or clone the branch in Colab and change the working directory to that
        checkout. The training scripts and pinned dependencies are there too.

        Group 05 contributors listed in the Campus snapshot are Işılay Yağmur
        Yeni, Åsta Emilie Bergum, Mina Özdoğan, Ayça Görgülü and Hamdi Alnaqeeb.
        The team reports a sixth contributor whose name still needs confirming
        in the hand-in roster.
    """)
    explain("""
        ## What I checked before training

        I used the three official files from the Kaggle competition. The labelled
        file has 12,120 pairs in 15 languages, and there are 5,195 test IDs.
        There are no missing texts, exact duplicate sentence pairs or exact
        pairs with conflicting labels in the original audit. There are 6,711
        rows with a repeated normalized premise. The class totals are 4,176
        entailment, 3,880 neutral and 4,064 contradiction. I used the original
        [EDA notebook](../01_data_loading_eda.ipynb) to inspect text lengths,
        overlap, negation and number cues. English has much more data, so I
        show counts with the language scores.

        One premise can appear with several hypotheses. I assign a normalized
        premise to just one partition, giving 9,667 training pairs and 2,453
        validation pairs. This prevents exact repeated premises from crossing
        that boundary. The near-duplicate check compares character sequences
        between unique validation and training premises. It found no unique
        validation premise above the 0.95 threshold. Translations and looser
        paraphrases can still cross the split.
        I keep the partition as a file of IDs so classmates can run the exact
        same comparison.
    """)
    show("""
        import json
        from pathlib import Path
        import pandas as pd
        from IPython.display import display
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

        # The notebook can be opened at the repository root or inside block1.
        root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                    if (p / 'preprocessing/split_manifest.csv').is_file())
        block = root / 'block1'
        original = block / 'refinement_results'
        transfer = block / 'ayca_transfer_results'
        hamdi_mlp = block / 'hamdi_feature_mlp_results'
        ayca = block / 'ayca_mlp_replay_results'
        tree_id = 'DecisionTree_legacy_selected2500_0'
        forest_id = 'RandomForest_legacy_selected2500_1'
        labels = ['entailment', 'neutral', 'contradiction']
        manifest = pd.read_csv(root / 'preprocessing/split_manifest.csv')
        validation_ids = set(manifest.loc[manifest.split.eq('validation'), 'id'])
        assert manifest.id.is_unique and len(validation_ids) == 2453
        display(manifest.split.value_counts().rename('rows').to_frame())
    """)
    explain("""
        ## How I turn a pair of sentences into numbers

        The original pipeline keeps the premise and hypothesis in separate
        feature blocks. I normalize Unicode and spacing while keeping words like
        “not” and keeping numbers. I use word and character n-grams, which are
        short sequences of words or characters. TF-IDF gives a sequence more
        weight if it is useful in a document and less weight if it appears
        almost everywhere. A training-only chi-square filter selects 2,500
        text columns. Another 57 columns describe the pair, grammar and
        language. For example, I count words introduced by the hypothesis and
        mark cues like negation or a new number. I use POS tagging to count types
        of words, such as nouns and verbs. The original taggers cover English
        and Russian, with coverage flags for other languages.

        Ayça’s pipeline adds frozen LaBSE sentence vectors and uses multilingual
        Stanza tags. I can compare two vectors using their difference, product
        and cosine similarity. PCA compresses the vector block before the MLP.
        Stanza covered 14 languages in that run, with no Swahili tags. The
        pretrained models generate features and the team trains the classifier.
        We cannot rule out text overlap in pretraining. See the [POS lesson](https://campusvirtual.uclm.es/mod/url/view.php?id=1259100)
        and [vectorisation lesson](https://campusvirtual.uclm.es/mod/url/view.php?id=1259105).
    """)
    explain("""
        ## What the two models learn

        A decision tree asks a series of questions about the input features
        and reaches a leaf with a class distribution. The Random Forest trains
        trees on bootstrap samples and considers a random subset of features at
        each split. The forest averages their probabilities. Aggregating
        diverse trees can reduce the instability of a single tree. The number
        of trees affects runtime and stability, while the minimum leaf size
        and number of features considered affect how specific each split can be.

        An MLP learns a weighted sum and a bias for each hidden unit. ReLU lets
        the units represent nonlinear patterns. The three output units use
        softmax to give class probabilities. Cross-entropy penalizes confident
        wrong answers. Adam updates the learned weights after each batch, and
        L2 regularization discourages large weights. For both networks, the
        input layer has one value per column of the fitted feature matrix.
        The [ensembles lesson](https://campusvirtual.uclm.es/mod/resource/view.php?id=1259071)
        and [multiclass neural networks notebook](https://campusvirtual.uclm.es/mod/url/view.php?id=1259080)
        cover the ideas behind these choices.
    """)
    explain("""
        ## How I choose settings

        I divide the training partition into three folds by premise. For each
        turn, I learn the vocabulary and any feature selection or PCA on the
        other two folds, train on those rows and score the held-out fold. The
        mean accuracy guides selection. Macro-F1 helps check performance across
        all classes and is used as a tie-break where specified by the runner.
        Once settings are chosen, I refit on the training partition and read
        the scores on the same 2,453 validation IDs. The shared validation has
        already been inspected by the group, so treat it as a comparison set.

        The forest search includes different numbers of trees, leaf sizes
        and feature sampling settings. The MLP search on my features tests
        layer width, L2 strength and training epochs. Ayça’s independent replay
        uses her feature definitions and MLP settings. Its training-only CV
        is a new check and cannot recover the history of her original Colab run.
        Her submitted configuration used one layer with 128 units and alpha
        0.0001. Mina's completed Colab run also selected a 128-unit MLP with
        LaBSE, using alpha 0.01. Her forest uses text SVD and 128 LaBSE PCA
        components. Her MLP uses sparse TF-IDF and 256 whitened components.
        They share the input examples and the source features. I interpret
        the difference as a comparison of complete pipelines.
    """)
    show("""
        # A few representative rows from the saved training-only searches.
        forest_cv = pd.read_csv(original / 'cv_results.csv')
        display(forest_cv.loc[forest_cv.name.str.startswith('RandomForest_legacy'),
                               ['params', 'cv_accuracy', 'cv_macro_f1', 'fit_seconds']].round(4))
        for folder in (hamdi_mlp, ayca):
            search = folder / 'cv_results.csv'
            if search.is_file():
                print(folder.name)
                display(pd.read_csv(search).round(5))
    """)
    explain("""
        ## Validation results and Kaggle scores

        Accuracy is the share of pairs classified correctly. Macro-F1 averages
        three class-level F1 scores equally. Precision asks how often a predicted
        label was right. Recall asks how much of a true class we found. The
        confusion matrix places actual classes in rows and predictions in
        columns. A blank Kaggle score means that run does not have a recorded
        competition submission. Fit times use the scope shown in the table
        and depend on the machine. Kaggle runtimes include notebook setup.
    """)
    show("""
        validation_results = pd.read_csv(original / 'validation_results.csv').set_index('name')
        runs = {}
        def add_run(name, path, features, fit_seconds, time_scope, kaggle):
            frame = pd.read_csv(path)
            if 'prediction' not in frame.columns:
                frame = frame.rename(columns={'predicted': 'prediction'})
            assert frame.id.is_unique and set(frame.id) == validation_ids
            runs[name] = (frame, features, fit_seconds, time_scope, kaggle)

        for name, run_id, kaggle in [('Decision Tree', tree_id, None),
                                     ('Original Random Forest', forest_id, 0.54687)]:
            add_run(name, original / f'{run_id}_predictions.csv', 'Hamdi features',
                    validation_results.loc[run_id, 'fit_seconds'], 'local feature fit + model fit', kaggle)
        transfer_metrics = json.loads((transfer / 'metrics.json').read_text(encoding='utf-8'))
        add_run('Random Forest on Ayça features', transfer / 'validation_predictions.csv',
                'Ayça features', transfer_metrics['seconds'], 'local validation fit and prediction', 0.53012)

        hamdi_metrics = json.loads((hamdi_mlp / 'metrics.json').read_text(encoding='utf-8'))
        add_run('MLP on Hamdi features', hamdi_mlp / 'validation_predictions.csv',
                'Hamdi features', hamdi_metrics['mlp_fit_seconds'], 'local classifier fit', None)
        replay_paths = sorted(ayca.glob('*_metrics.json'))
        for path in replay_paths:
            metrics = json.loads(path.read_text(encoding='utf-8'))
            name = {'published_settings': 'Ayça MLP (published settings replay)',
                    'cv_selected': 'Ayça MLP (replay CV choice)'}[metrics['run']]
            add_run(name, ayca / f"{metrics['run']}_validation_predictions.csv",
                    'Ayça features', metrics['classifier_fit_seconds'], 'local classifier fit',
                    0.58113 if metrics['run'] == 'published_settings' else None)

        reference = runs['Original Random Forest'][0].set_index('id').label.sort_index()
        rows = []
        for name, (frame, features, seconds, scope, kaggle) in runs.items():
            assert frame.set_index('id').label.sort_index().equals(reference)
            rows.append({'model': name, 'features': features,
                         'validation accuracy': accuracy_score(frame.label, frame.prediction),
                         'validation macro-F1': f1_score(frame.label, frame.prediction, average='macro'),
                         'seconds': seconds, 'timed step': scope, 'Kaggle accuracy': kaggle})
        # Mina's notebook provides saved aggregate results. The separate
        # per-ID prediction export was not part of the notebook attachment.
        mina = json.loads((block / 'mina_colab_results.json').read_text(encoding='utf-8'))
        assert mina['validation_rows'] == len(validation_ids)
        for result in mina['validation_summary']:
            if result['role'] != 'main':
                continue
            row = {'model': f"Mina {result['model']} (Colab)", 'features': 'Mina pipeline',
                   'validation accuracy': result['val_acc'],
                   'validation macro-F1': result['val_f1_macro'],
                   'seconds': result['runtime_min'] * 60, 'timed step': 'Colab CV and refit'}
            if result['model'] == 'MLP + LaBSE':
                row['Kaggle accuracy'] = 0.58036
            rows.append(row)
        display(pd.DataFrame(rows).round(5))

        architectures = [{'run': 'Hamdi', 'inputs': hamdi_metrics['input_features'],
                          'epochs': hamdi_metrics['epochs_run'],
                          'trainable parameters': hamdi_metrics['trainable_parameter_count'],
                          'feature fit (s)': hamdi_metrics['feature_seconds']}]
        for path in replay_paths:
            metrics = json.loads(path.read_text(encoding='utf-8'))
            architectures.append({'run': metrics['run'], 'inputs': metrics['input_features'],
                                  'epochs': metrics['actual_epochs'],
                                  'trainable parameters': metrics['trainable_parameter_count'],
                                  'feature fit (s)': metrics['feature_seconds']})
        display(pd.DataFrame(architectures).round(2))
    """)
    explain("""
        On my original features, the network's validation accuracy was 53.24%
        and the forest's was 54.67%. The forest alone got 254 pairs right,
        while the MLP alone got 219 right. The MLP's CV accuracy fell as I
        trained longer even though its training accuracy rose. I kept the
        128-unit model with alpha 0.01 and 12 epochs, which scored highest in
        the training-only CV for this experiment. I kept the feature values
        identical for this comparison. Scaling the numeric features for the
        MLP would be a different experiment.

        For Ayça's representation the training folds slightly favored
        alpha 0.001 with 128 units (60.87% mean accuracy vs 60.81% for the
        published alpha 0.0001). Both reached 61.52% on shared validation.
        The Kaggle column belongs to the original submission. Repeating the
        experiment here does not tell us which searches ran in an earlier
        Colab session.

        Mina's saved Colab outputs use the shared GitHub manifest and report
        the same 2,453 validation rows. Her MLP + LaBSE scored 60.74% mean
        CV accuracy and 61.76% validation accuracy. She reports 61.57%
        macro-F1. Her saved class and language figures are in the Colab
        reading copy in the Campus bundle. The aggregate table above comes
        from the saved outputs. A paired comparison by ID would use her
        separate `validation_predictions.csv` export.

        The shared validation has 2,453 rows from 1,642 normalized premises.
        There are 1,384 rows whose premise occurs more than once in that
        partition. Mina's intervals resample individual rows, which can
        understate uncertainty when predictions for the same premise are
        related. I treat those intervals as descriptive. A paired interval
        for models from different notebooks would join on ID and resample
        whole premise groups.

        The outer folds keep matching normalized premises together. Mina's
        MLP still uses a random row-based subset inside each training fold
        to decide when to stop. That can affect the fitted model and gives
        a different kind of check from the grouped outer evaluation.
        Her similarity audit flags 211 validation rows with a training
        premise cosine score of at least 0.90. That is a useful screening
        threshold. Confirming translations would require reading the pairs.

        For the replay with the submitted settings, accuracy is 61.52% and
        macro-F1 is 61.33%. The overall numbers are close. Class recall still
        varies: the replay found 593 of 856 entailments and 446 of 818
        contradictions. I look at the matrix and sample counts before using
        the overall score to describe any one class or language.
    """)
    explain("""
        ## Where the classifiers make mistakes

        A score can hide which relation is hardest. Below I show the same three
        class counts for each model and the size of every language subset.
        Small differences on a language with a few dozen examples can move
        substantially with only a few predictions.

        Here are three examples from our actual held-out predictions. I use
        the full sentences and the official labels. The explanations are
        plausible reasons for the errors rather than claims about the models’
        internal reasoning.
    """)
    show("""
        for name, (frame, *_) in runs.items():
            print(name)
            report = classification_report(frame.label, frame.prediction, labels=[0, 1, 2],
                                           target_names=labels, output_dict=True, zero_division=0)
            display(pd.DataFrame(report).T.loc[labels, ['precision', 'recall', 'f1-score', 'support']].round(3))
            display(pd.DataFrame(confusion_matrix(frame.label, frame.prediction, labels=[0, 1, 2]),
                                 index=labels, columns=labels))

        by_language = pd.DataFrame()
        for name, (frame, *_) in runs.items():
            correct = frame.assign(correct=frame.label.eq(frame.prediction)).groupby('language').correct
            by_language['n'] = correct.size()
            by_language[name] = correct.mean()
        display(by_language.sort_values('n', ascending=False).round(3))

        baseline = runs['Original Random Forest'][0].set_index('id')
        examples = ['9832b523a0', 'b3c705a914', '80f6ac92a4']
        excerpt = baseline.loc[examples, ['premise', 'hypothesis', 'label', 'prediction']].copy()
        excerpt = excerpt.rename(columns={'prediction': 'Original Random Forest'})
        for name, (frame, *_) in runs.items():
            excerpt[name] = frame.set_index('id').prediction
        for column in ['label', *runs]:
            excerpt[column] = excerpt[column].map(dict(enumerate(labels)))
        with pd.option_context('display.max_colwidth', None):
            display(excerpt)
    """)
    explain("""
        - **9832b523a0.** Paying someone to do the gardening does not reveal
          how the speaker feels about gardening. The official label is neutral.
          The forest predicted contradiction. Here a phrase such as “never
          developed a love” looks negative even though it adds information.
        - **b3c705a914.** “Proving them right” and “showing that they were correct”
          express the same idea. Low exact word overlap can make a paraphrase
          hard for a lexical representation. The forest predicted neutral.
        - **80f6ac92a4.** “Need to look at” and “can completely ignore” disagree,
          even though both sentences mention roles, implications and mobility.
          The forest predicted entailment. Shared vocabulary can conceal a
          reversal in what the sentence actually says.

        In a future experiment I would try stronger POS coverage for the
        original forest and keep likely translations together when building a
        fresh validation split. I would check both changes inside training
        folds and record their extra preprocessing time. This run keeps the
        original split so the team can compare its results by ID.
    """)
    explain("""
        ## Which result goes into the competition evidence

        I recommend Ayça’s MLP + LaBSE version 379906921 for the group’s
        declaration. The public score was 0.58113, and the 9 December course
        snapshot lists Group05! fourth in class and 55th of 82 overall. This is
        a dated snapshot. The lower score of the feature-transfer forest shows
        why I keep local validation and Kaggle results in separate columns.
        The case for each classifier comes from the experiments on training
        and validation. The competition column documents the submitted run.
        [Kaggle version](https://www.kaggle.com/code/ayagrgl/group05-block1-mlp-histgb-labse?scriptVersionId=379906921) ·
        [Course leaderboard](https://campusvirtual.uclm.es/mod/resource/view.php?id=1487002).

        Kaggle’s submit mode fits the frozen pipeline on all labelled rows and
        predicts the 5,195 official test IDs. Our experiment notebooks keep
        the earlier training fits, fold results and the held-out evaluation.
        Both parts are needed to follow the work from experiment to submission.
        See the repository instructions for the official CSVs, package versions,
        seed 42, result paths and the saved Block 2 notebook. The
        [score record](KAGGLE_FINAL_EVIDENCE.md) contains the exact timestamp,
        hash and independent competition-refit check.
    """)

    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
    )
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(notebook, TARGET)
    return TARGET


if __name__ == "__main__":
    print(build())
