"""Rebuild the executed report from the saved topic and classifier outputs."""

import json
from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "block2/06_BERTopic_Block2_Assessment.ipynb"


def build():
    cells = []

    def explain(text):
        cells.append(nbformat.v4.new_markdown_cell(dedent(text).strip()))

    def show(source):
        cells.append(nbformat.v4.new_code_cell(dedent(source).strip()))

    explain("""
        # Block 2 · Do topics help our MLP compare two sentences?

        Group 05 · Machine Learning Techniques · UCLM · [Team roster](../README.md#campus-hand-in)

        In Block 1 our model decides whether a hypothesis follows from a
        premise, adds new information, or contradicts it. I use Ayça's
        MLP + LaBSE here because it gave us our highest recorded Kaggle
        score. I wanted to see whether telling that model what a pair is
        about helps it choose the right relation.

        I compare the original model and two copies with topic features.
        I keep the same examples, split, source features and MLP settings.
        The topics come from the executed Colab run. The new MLP fits use
        those assignments and the original Block 1 features.
        [Competition entry](../block1/KAGGLE_FINAL_EVIDENCE.md).

        ## What goes into a document

        I join the two sentences with premise and hypothesis markers so
        the topic can describe the content of both. The topic models fit on
        the 9,667 training pairs without NLI labels. I then transform the
        same 2,453 validation pairs used in Block 1. This covers all 15
        languages. Identical normalized premises stay together across the
        split. Translations and paraphrases can still cross it.

        An exact repeated training pair would be fitted once and mapped back
        to its rows. All 9,667 training pairs were unique in the saved run.
        I use NLI labels afterwards to describe topic counts and errors.
    """)
    show("""
        import hashlib
        import json
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from IPython.display import display
        from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                                     classification_report, f1_score, roc_auc_score, roc_curve)

        root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                    if (p / 'preprocessing/split_manifest.csv').is_file())
        topics = root / 'block2/colab_results'
        mlp = root / 'block2/mlp_results'
        labels = ['entailment', 'neutral', 'contradiction']
        names = {'baseline': 'MLP + LaBSE', 'HDBSCAN': 'With HDBSCAN', 'KMeans': 'With K-means'}
        metrics = json.loads((mlp / 'metrics.json').read_text(encoding='utf-8'))
        assignment_path = topics / 'topic_assignments.csv'
        assignment_bytes = assignment_path.read_bytes().replace(b'\\r\\n', b'\\n')
        assert hashlib.sha256(assignment_bytes).hexdigest() == metrics['topic_assignments_sha256']
        assignments = pd.read_csv(assignment_path).set_index('id')
        manifest = pd.read_csv(root / 'preprocessing/split_manifest.csv').set_index('id')
        assert assignments.index.is_unique and assignments.split.sort_index().equals(manifest.split.sort_index())
        assert assignments.split.value_counts().to_dict() == {'train': 9667, 'validation': 2453}
        counts = {split: pd.read_csv(topics / f'{split}_language_class_counts.csv', index_col=0).sum().tolist()
                  for split in ('training', 'validation')}
        display(pd.DataFrame.from_dict(counts, orient='index', columns=labels))
    """)
    explain("""
        ## How I find topics

        The frozen multilingual MiniLM encoder represents each pair with 384
        numbers. I learn PCA from training embeddings, reduce them to 50
        dimensions and apply the same projection to validation. It kept about
        61.87% of the training variance. Both clusterers use the same coordinates.

        - **HDBSCAN** looks for dense groups and can leave documents out. I used
          minimum cluster size 45 and minimum samples 10. It found three groups
          and marked 8,228 training pairs as noise.
        - **K-means** assigns every document to its closest center. I set 20
          groups and used ten initializations.

        BERTopic joins the documents in each group and uses c-TF-IDF to find
        words that distinguish it from the other groups. The tokenizer and
        English stop list have limits across languages. MiniLM's published
        language list omits Swahili. Its earlier training may include NLI data
        or competition text. I used frozen weights and supplied no external labels.
        [MiniLM model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
    """)
    show("""
        display(pd.read_csv(topics / 'topic_comparison.csv').round(4))
        fitted = assignments[assignments.split.eq('train')]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), constrained_layout=True)
        for method, ax in zip(('HDBSCAN', 'KMeans'), axes):
            sizes = fitted[method].value_counts().sort_index()
            ticks = ['Noise' if i == -1 else str(i) for i in sizes.index]
            ax.bar(ticks, sizes.values, color=['#a8a8a8' if i == -1 else '#247a86' for i in sizes.index])
            ax.set(title=method, xlabel='Topic ID', ylabel='Training pairs')
        plt.show()

        fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        for method, ax in zip(('HDBSCAN', 'KMeans'), axes):
            table = pd.read_csv(topics / f'{method}_train_topic_class_counts.csv', index_col='topic')
            shares = table.div(table.sum(axis=1), axis=0)
            heat = ax.imshow(shares, aspect='auto', vmin=0.15, vmax=0.50, cmap='Blues')
            ax.set(title=method, yticks=range(len(table)),
                   yticklabels=[f'{i} (n={n})' for i, n in table.sum(axis=1).items()],
                   xticks=range(3), xticklabels=labels, xlabel='NLI class')
            ax.tick_params(axis='y', labelsize=8)
        fig.colorbar(heat, ax=axes, label='Share within topic')
        plt.show()
    """)
    explain("""
        ## What the groups contain

        I read each group using its frequent words, example pairs and class
        counts. HDBSCAN topic 0 is broad and mixed. Topic 1 contains words
        such as church and tower, supported by examples about old buildings
        and sites. Topic 2 contains investment and gdp, with documents about
        saving. It has 18 entailments, 21 neutral pairs and 22 contradictions.
        Topic and NLI label describe different aspects of each pair.

        K-means also finds groups related to administration, finance and
        landmarks. Language sometimes helps explain a group. K-means topic 19
        contains 248 Swahili pairs out of 282, while the training split has 307
        Swahili pairs in total. I check the documents before giving a mixed
        group a subject label.
    """)
    show("""
        inspection = json.loads((topics / 'topic_inspection.json').read_text(encoding='utf-8'))
        focus = {'HDBSCAN': {0, 1, 2}, 'KMeans': {3, 7, 12, 19}}
        representatives = {
            arm: json.loads((topics / f'{arm}_representative_documents.json').read_text(encoding='utf-8'))
            for arm in focus
        }
        for item in inspection:
            arm, topic = item['algorithm'], item['topic']
            if topic in focus[arm]:
                print(f"{arm} {topic} · {item['n']:,} training pairs")
                print('Words:', ', '.join(item['top_words'][:5]))
                print('Representative document:', representatives[arm][str(topic)][0], '\\n')
        display(pd.read_csv(topics / 'KMeans_train_topic_language_counts.csv', index_col='topic').loc[[19]])
    """)
    explain("""
        ## Compare the classifier with and without topics

        Each fit uses Ayça's text and POS features, sentence-pair features
        and LaBSE representation. I kept one hidden layer of 128 units,
        alpha 0.0001 and seed 42. The feature pipeline learns vocabulary,
        scaling and reduction from training rows. The topic encoder learns
        its categories there too. Topic columns are membership indicators.
        HDBSCAN noise has its own column.

        Adding topic columns changes the weight matrix dimensions, which
        can affect initialization. The three fits use one seed. The internal
        early-stopping subset is row-based within training. The outer
        validation split keeps normalized premises apart.

        Accuracy counts correct labels. Macro-F1 weights each class equally.
        Confusion matrices show gold labels in rows and predictions in
        columns. A one-vs-rest ROC curve uses the probabilities for a class
        and asks how those scores rank it against the other classes.
    """)
    show("""
        pred = pd.read_csv(mlp / 'validation_predictions.csv').set_index('id')
        ids = set(manifest.index[manifest.split.eq('validation')])
        assert pred.index.is_unique and set(pred.index) == ids
        original = pd.read_csv(root / 'block1/ayca_mlp_replay_results/published_settings_validation_predictions.csv').set_index('id')
        assert pred.label.equals(original.loc[pred.index, 'label'])
        assert pred.baseline_prediction.equals(original.loc[pred.index, 'prediction'])
        print(f'Baseline matches all {len(pred):,} Block 1 validation predictions.')

        scores, reports = [], []
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        for (arm, name), ax in zip(names.items(), axes):
            probs = pred[[f'{arm}_probability_{k}' for k in range(3)]].to_numpy()
            predicted = pred[f'{arm}_prediction']
            assert np.allclose(probs.sum(axis=1), 1) and np.array_equal(probs.argmax(axis=1), predicted)
            result = metrics['runs'][arm]
            actual = (accuracy_score(pred.label, predicted), f1_score(pred.label, predicted, average='macro'),
                      roc_auc_score(pred.label, probs, multi_class='ovr'))
            np.testing.assert_allclose(actual, [result['accuracy'], result['macro_f1'], result['macro_auroc']])
            auc = {label: roc_auc_score(pred.label.eq(k), probs[:, k]) for k, label in enumerate(labels)}
            np.testing.assert_allclose(list(auc.values()), list(result['per_class_auroc'].values()))
            scores.append({'model': name, 'accuracy': actual[0], 'macro-F1': actual[1], 'macro-AUROC': actual[2],
                           **{f'AUROC {label}': score for label, score in auc.items()}, 'inputs': result['features'],
                           'epochs': result['epochs'], 'fit + predict (s)': result['fit_predict_seconds']})
            confusion = ConfusionMatrixDisplay.from_predictions(
                pred.label, predicted, display_labels=labels, ax=ax, colorbar=False, cmap='Blues')
            np.testing.assert_array_equal(confusion.confusion_matrix, result['confusion_matrix'])
            ax.tick_params(axis='x', labelrotation=25)
            ax.set_title(name)
            report = pd.DataFrame(classification_report(
                pred.label, predicted, target_names=labels, output_dict=True, zero_division=0))
            reports.append(report.loc[['precision', 'recall'], labels].T.assign(model=name))
        display(pd.DataFrame(scores).set_index('model').T.round(4))
        plt.show()
        display(pd.concat(reports).reset_index(names='class').set_index(['model', 'class']).round(4))

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        for (arm, name), ax in zip(names.items(), axes):
            for k, label in enumerate(labels):
                fpr, tpr, _ = roc_curve(pred.label.eq(k), pred[f'{arm}_probability_{k}'])
                ax.plot(fpr, tpr, label=f"{label} {metrics['runs'][arm]['per_class_auroc'][label]:.3f}")
            ax.plot([0, 1], [0, 1], linestyle='--', color='grey')
            ax.set(title=name, xlabel='False positive rate', ylabel='True positive rate')
            ax.legend(loc='lower right', fontsize=8)
        plt.show()
    """)
    explain("""
        ## Where decisions change

        I compare mistakes topic by topic on the shared validation IDs.
        Check the sample count before drawing conclusions about an individual
        topic. One or two examples can move a small topic's error rate a lot.
    """)
    show("""
        cases = pred.join(assignments[list(names)[1:]], validate='one_to_one')
        changes = []
        for arm in ('HDBSCAN', 'KMeans'):
            baseline_ok = cases.baseline_prediction.eq(cases.label)
            topic_ok = cases[f'{arm}_prediction'].eq(cases.label)
            per_topic = cases.assign(base_wrong=~baseline_ok, topic_wrong=~topic_ok).groupby(arm).agg(
                n=('label', 'size'), baseline_errors=('base_wrong', 'sum'), topic_errors=('topic_wrong', 'sum'))
            assert per_topic.n.sum() == len(pred)
            print(f"{names[arm]} corrected {(~baseline_ok & topic_ok).sum()} errors and introduced {(baseline_ok & ~topic_ok).sum()}.")
            display(per_topic.assign(change=per_topic.topic_errors-per_topic.baseline_errors))
            run = metrics['runs'][arm]
            lo, hi = run['group_bootstrap_95ci']
            changes.append({'model': names[arm], 'change in accuracy (pp)': 100*run['accuracy_delta'],
                            'group bootstrap low (pp)': 100*lo, 'group bootstrap high (pp)': 100*hi})
        display(pd.DataFrame(changes).round(3))

        examples = ['51c78ab7d8', '9a9ba7206b', '6e824bf7d0', '13b45995ef']
        text_rows = pd.read_csv(root / 'block1/refinement_results/RandomForest_legacy_selected2500_1_predictions.csv').set_index('id')
        show_cols = ['label', 'baseline_prediction', 'HDBSCAN_prediction', 'KMeans_prediction']
        sample = cases.loc[examples, show_cols].join(text_rows[['premise', 'hypothesis']])
        for column in show_cols:
            sample[column] = sample[column].map(dict(enumerate(labels)))
        with pd.option_context('display.max_colwidth', None):
            display(sample)
    """)
    explain("""
        The third lesson and first lesson disagree. HDBSCAN corrects the
        original model's entailment call on that pair. For “Pardon me” and
        “Excuse me,” HDBSCAN changes a correct entailment call to
        contradiction. Both pairs fall in HDBSCAN topic 0.

        K-means corrects the abandoned-city example, where a city you can
        eat and shop in conflicts with a claim of long abandonment. In the
        cable example, the premise says they have cable and the hypothesis
        adds a five-year duration. The original model calls it neutral;
        the K-means version calls it contradiction.

        ## What I would submit

        The original MLP and the K-means version got 1,509 validation pairs
        right each. K-means changed which pairs it got right, and its
        macro-F1 was lower. HDBSCAN got two fewer right. Both paired
        intervals include zero. Most pairs were assigned to HDBSCAN's noise
        group, so many received the same extra indicator. Topic information
        says what a pair discusses; its logical relation still depends on
        what the sentences claim. I would keep the original MLP
        for the competition. Its recorded Kaggle accuracy is 58.113%.
        The topic variants were evaluated on local validation.

        ## Run it again

        The report cells read saved results. See the project README for
        how to download the official competition CSVs, use the frozen
        LaBSE and POS caches, rerun the MLP fits, and regenerate the
        Colab topic assignments. The two environments are listed below.
        [Project README](../README.md#reproduce-the-notebooks).
    """)
    show("""
        colab = json.loads((topics / 'environment.json').read_text(encoding='utf-8'))
        plan = json.loads((topics / 'plan.json').read_text(encoding='utf-8'))
        print('Colab topic runtime:', colab['python'], colab['packages'])
        print('Topic encoder:', plan['embedding_model'], 'revision', plan['embedding_revision'])
        print('Topic seed:', plan['seed'])
        print('Local MLP runtime:', metrics['environment'])
        print('MLP settings:', metrics['fit_settings'])
        print('Fit shared NLP features and transform validation (s):', round(metrics['shared_feature_seconds'], 2))
    """)
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
    )
    NotebookClient(notebook, timeout=180, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, TARGET)
    return TARGET


if __name__ == "__main__":
    print(build())
