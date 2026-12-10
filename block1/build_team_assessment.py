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
        # Block 1 · Multilingual natural language inference

        Group 05 · Machine Learning Techniques · UCLM · [Group information](../README.md#group-information)

        Natural language inference classifies the relation between a premise and a
        hypothesis. For the premise “A child is playing in a park,” “Someone is
        playing” is entailment, “The park is in Toledo” is neutral, and “Nobody
        is playing” is contradiction. These relations are coded as 0, 1 and 2.

        The supervised work began with the TF-IDF and POS baseline. A matched
        comparison then changed the classifier from a Random Forest to an MLP
        while holding the feature values fixed. Later experiments evaluated
        pipelines that also use frozen LaBSE embeddings. The final Block 2
        experiment extends the MLP + LaBSE competition model with topic features.
        [Executed baseline](evidence/04_Final_Block1_Review.ipynb) · [Block 1 file guide](README.md).
    """)
    explain("""
        ## Data and validation design

        The official training file contains 12,120 pairs across 15 languages;
        the test file has 5,195 IDs. The training audit found zero missing texts,
        duplicate sentence pairs or conflicting labels on identical pairs. The
        class totals are 4,176 entailments, 3,880 neutral pairs and 4,064 contradictions.

        A normalized premise can have several hypotheses. In the exploratory
        analysis, 6,711 rows belonged to a repeated premise. Grouping by premise
        reduces the chance of seeing the same context in training and validation.
        The shared split contains 9,667 training pairs and 2,453 validation pairs.
        The character-similarity audit found no unique validation premise above
        the 0.95 threshold, and translations or loose paraphrases can still cross
        the split. English is much more frequent, so language scores include counts.
        [Exploratory analysis](../01_data_loading_eda.ipynb) · [Preprocessing](../preprocessing/01_NLI_Preprocessing.ipynb) · [Split manifest](../preprocessing/split_manifest.csv).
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
        ## Feature representations

        Unicode and whitespace normalization preserve negation and numbers.
        Premise and hypothesis are vectorized separately so directional cues
        remain available. Word n-grams capture short expressions, while
        character n-grams provide overlapping fragments across languages and
        word forms. TF-IDF limits the influence of very frequent sequences.
        A training-only chi-square filter selects 2,500 text columns. Another
        57 features describe word overlap, negation, new numbers, POS and language.
        The POS taggers cover English and Russian; coverage flags identify the
        rows for which tagging is available.

        The LaBSE pipeline adds frozen sentence vectors and multilingual Stanza
        tags. Differences, products and cosine similarity describe how the two
        vectors relate, and PCA keeps the resulting vector block manageable.
        Stanza covered 14 languages in that run. Swahili remained untagged.
        The group trained the classifiers on the course data. Pretraining overlap
        with competition text cannot be ruled out.
        [POS lesson](https://campusvirtual.uclm.es/mod/url/view.php?id=1259100) · [Vectorisation lesson](https://campusvirtual.uclm.es/mod/url/view.php?id=1259105).
    """)
    explain("""
        ## Why these classifiers were compared

        A decision tree gives an interpretable baseline. A Random Forest averages
        class probabilities over trees trained on bootstrap samples. It also
        samples features at each split, which can reduce correlation between
        trees. The leaf-size setting controls how specific a split can become;
        the number of trees affects runtime and the stability of the average.

        The MLP tests whether nonlinear combinations of features help. For example,
        frequent words shared by both sentences may support entailment, while the
        combination of high overlap and new negation may support contradiction.
        A single ReLU hidden layer gives this comparison a straightforward
        nonlinear baseline at a manageable size. ReLU returns zero for negative
        inputs and passes positive inputs through. The activation was fixed,
        and the search compared hidden width, L2 regularization and epoch budget.
        Softmax produces probabilities over the three classes. Cross-entropy
        penalizes a low score on the correct class, Adam updates the weights in
        batches, and L2 discourages large weights. Batch size 512 and an initial
        learning rate of 0.001 were held fixed while tuning the chosen parameters.
        [Ensembles lesson](https://campusvirtual.uclm.es/mod/resource/view.php?id=1259071) · [Multiclass neural networks](https://campusvirtual.uclm.es/mod/url/view.php?id=1259080).
    """)
    explain("""
        ## Training-fold selection

        Three grouped folds are drawn from the 9,667 training pairs. In each
        round, vocabulary, selection, scaling and reduction are fitted inside
        the training fold before evaluation on its held-out pairs. Mean accuracy
        guides selection. Macro-F1 checks class-level balance and serves as a
        tie-break when specified by the runner. Final validation uses the same
        2,453 IDs in every run. This split has been inspected during development.

        The forest grid varies tree count, leaf size and feature sampling.
        The matched TF-IDF and POS MLP compares two hidden widths, two L2 settings
        and three epoch checkpoints. The independent LaBSE replay starts from
        Ayça’s published settings and compares six combinations within training.
        The published submission uses 128 hidden units and alpha 0.0001.
        Mina’s Colab run selected 128 hidden units and alpha 0.01. Its forest
        uses text SVD and 128 dense LaBSE columns; its MLP keeps sparse TF-IDF
        and uses 256 whitened components. This compares complete pipelines.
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

        Accuracy measures the share of correct decisions. Macro-F1 gives each
        class equal weight. Precision measures how many predicted examples of a
        class were correct; recall measures how many true examples were found.
        A confusion matrix places actual classes in rows and predictions in
        columns. The table also gives the runtime scope for each measurement,
        since one classifier fit and a complete cross-validation search have
        different costs. Kaggle accuracy is recorded for the submitted versions.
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
                                     ('Random Forest (TF-IDF + POS)', forest_id, 0.54687)]:
            add_run(name, original / f'{run_id}_predictions.csv', 'TF-IDF + pair + POS',
                    validation_results.loc[run_id, 'fit_seconds'], 'local feature fit + model fit', kaggle)
        transfer_metrics = json.loads((transfer / 'metrics.json').read_text(encoding='utf-8'))
        add_run('Random Forest (LaBSE transfer)', transfer / 'validation_predictions.csv',
                'TF-IDF + pair + Stanza POS + LaBSE', transfer_metrics['seconds'], 'local validation fit and prediction', 0.53012)

        hamdi_metrics = json.loads((hamdi_mlp / 'metrics.json').read_text(encoding='utf-8'))
        add_run('MLP (TF-IDF + POS)', hamdi_mlp / 'validation_predictions.csv',
                'TF-IDF + pair + POS', hamdi_metrics['mlp_fit_seconds'], 'local classifier fit', None)
        replay_paths = sorted(ayca.glob('*_metrics.json'))
        for path in replay_paths:
            metrics = json.loads(path.read_text(encoding='utf-8'))
            name = {'published_settings': 'MLP + LaBSE (Kaggle configuration)',
                    'cv_selected': 'MLP + LaBSE (grouped CV selection)'}[metrics['run']]
            add_run(name, ayca / f"{metrics['run']}_validation_predictions.csv",
                    'TF-IDF + pair + Stanza POS + LaBSE', metrics['classifier_fit_seconds'], 'local classifier fit',
                    0.58113 if metrics['run'] == 'published_settings' else None)

        reference = runs['Random Forest (TF-IDF + POS)'][0].set_index('id').label.sort_index()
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
            row = {'model': f"{result['model']} (Colab)", 'features': 'Colab representation',
                   'validation accuracy': result['val_acc'],
                   'validation macro-F1': result['val_f1_macro'],
                   'seconds': result['runtime_min'] * 60, 'timed step': 'Colab CV and refit'}
            if result['model'] == 'MLP + LaBSE':
                row['Kaggle accuracy'] = 0.58036
            rows.append(row)
        display(pd.DataFrame(rows).round(5))

        architectures = [{'run': 'MLP (TF-IDF + POS)', 'inputs': hamdi_metrics['input_features'],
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
        ## What the results show

        With all 2,557 inputs fixed, the Random Forest reached 54.67% accuracy
        and the MLP reached 53.24%. The forest alone got 254 pairs right, and
        the MLP alone got 219 right. Mean MLP training accuracy increased across
        later checkpoints while mean CV accuracy fell. The 128-unit model with
        alpha 0.01 and 12 epochs led the training-fold search. Changing the
        feature scaling would be a separate experiment.

        For the LaBSE replay, alpha 0.001 with 128 units had 60.87% mean CV
        accuracy. The published alpha 0.0001 reached 60.81% with the same width.
        Each reached 61.52% validation accuracy. The Kaggle column belongs to
        the original submission. The replay documents a fresh training-fold
        search.

        The independent Colab MLP + LaBSE scored 60.74% mean CV accuracy and
        61.76% validation accuracy, with 61.57% macro-F1. Its per-class and
        language figures appear in the executed Colab appendix in the Campus
        bundle. The comparison table uses the aggregate results from that run.
        A paired analysis across notebooks would use the separate ID-level
        Colab prediction export.

        The 2,453 validation rows contain 1,642 normalized premise groups,
        including 1,384 rows in repeated-premise groups. Row-wise confidence
        intervals are descriptive because errors within a premise can be
        related. A paired difference across experiments is better assessed by
        joining by ID and resampling whole premise groups. The MLP’s own early
        stopping uses a row-based subset within each training fold.

        The LaBSE similarity audit flagged 211 validation rows with a training
        premise cosine score of at least 0.90. This is a screening threshold
        for related text. In the published-settings replay, the model recovered
        593 of 856 entailments and 446 of 818 contradictions. That gap matters
        even though the aggregate accuracy and macro-F1 are close.
    """)
    explain("""
        ## Errors and language coverage

        Each confusion matrix uses the same class counts. The language table
        reports subset sizes because a few decisions can noticeably change a
        small language score. The examples below use the original sentences and
        official labels. Their explanations describe plausible feature behavior.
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

        baseline = runs['Random Forest (TF-IDF + POS)'][0].set_index('id')
        examples = ['9832b523a0', 'b3c705a914', '80f6ac92a4']
        excerpt = baseline.loc[examples, ['premise', 'hypothesis', 'label', 'prediction']].copy()
        excerpt = excerpt.rename(columns={'prediction': 'Random Forest (TF-IDF + POS)'})
        for name, (frame, *_) in runs.items():
            excerpt[name] = frame.set_index('id').prediction
        for column in ['label', *runs]:
            excerpt[column] = excerpt[column].map(dict(enumerate(labels)))
        with pd.option_context('display.max_colwidth', None):
            display(excerpt)
    """)
    explain("""
        - **9832b523a0.** Paying for gardening leaves the speaker’s feelings
          unknown. The forest called this a contradiction; the official answer
          is neutral. The hypothesis adds a negative phrase about interest.
        - **b3c705a914.** “Proving them right” and “showing that they were correct”
          express the same idea. The forest predicted neutral. Different wording
          limits the evidence from exact word overlap.
        - **80f6ac92a4.** “Need to look at” and “can completely ignore” disagree.
          The forest predicted entailment. Both sentences share vocabulary about
          roles and mobility, even though their instructions conflict.

        Stronger multilingual POS coverage and a fresh validation split
        that groups likely translations are two tractable follow-ups. A new
        split would be declared before tuning and would preserve comparisons
        by ID within that experiment.
    """)
    explain("""
        ## Competition evidence

        The recommended competition entry is MLP + LaBSE, version 379906921.
        Its public accuracy was 0.58113. The 9 December course snapshot lists
        Group05! fourth in class and 55th of 82 overall. These are dated results.
        The Kaggle notebook refits the fixed configuration on all 12,120
        labelled rows and predicts the 5,195 official test IDs. The archived
        CSV, version, date, and independent refit comparison are linked below.
        [Score record](KAGGLE_FINAL_EVIDENCE.md) · [Course leaderboard](https://campusvirtual.uclm.es/mod/resource/view.php?id=1487002).

        ## Reproduction

        The report reads saved outputs from the project checkout. The report
        environment uses the versions in [requirements-block1.txt](../requirements-block1.txt).
        Initialize from the repository root in Jupyter or clone the branch and
        change to that directory in Colab.

        - Data: download the [official competition files](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)
          and place train.csv, test.csv and sample_submission.csv in the data directory.
          The manifests fix the train, validation and fold IDs; the runners record seed 42.
        - Matched classifier experiment: run python -m block1.hamdi_feature_mlp
          with the report dependencies. The fitted POS pipelines use the NLTK
          English and Russian tagger resources.
        - LaBSE replay: use Python 3.13 with NumPy 2.1.3, pandas 2.3.3, SciPy
          1.16.3, scikit-learn 1.6.1, threadpoolctl and matplotlib. Place the
          original Kaggle notebook and Output archive under artifacts/ayca_transfer
          as ayca_original.ipynb and kaggle_outputs.zip. Extract the archive’s POS
          cache, LaBSE embeddings and split_manifest.csv to its cache subdirectory.
          The runner checks the archived hashes before fitting. Run
          python -m block1.ayca_mlp_replay --stage all.
        - Report: run python -m block1.build_team_assessment.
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
