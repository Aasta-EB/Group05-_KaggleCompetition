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
        # Block 2 · Topic analysis and predictive integration

        Group 05 · Machine Learning Techniques · UCLM · [Group information](../README.md#group-information)

        This block tests whether the topic of a sentence pair adds useful context
        to the MLP + LaBSE pipeline selected for the competition. Three fits use
        the same examples, split, source features and MLP settings. The first
        uses the original inputs. The other two add topic membership from
        HDBSCAN or K-means. The topics come from the executed Colab run; the
        final MLP fits use those saved assignments.
        [Original topic run](evidence/05_BERTopic_Block2_Colab_Executed.ipynb) · [Competition record](../block1/KAGGLE_FINAL_EVIDENCE.md).

        ## Corpus

        Each document joins the premise and hypothesis with role markers
        because either sentence can identify the subject of the pair. The topic
        models fit on the 9,667 training pairs without using NLI labels. The
        same 2,453 validation pairs from Block 1 are transformed by the fitted
        pipeline. Both partitions cover 15 languages. Identical normalized
        premises stay together; loose paraphrases or translations can still
        cross the split.

        Exact repeated training pairs would be fitted once and mapped back to
        their rows. All 9,667 training pairs were unique in the saved run. NLI
        labels are used afterwards to describe cluster composition and errors.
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
        ## Topic discovery and design choices

        Frozen multilingual MiniLM gives each text pair a 384-dimensional
        representation. Training-only PCA reduces this to 50 dimensions to
        limit the clustering cost while retaining 61.87% of the training variance.
        Using the same coordinates isolates the effect of clustering.

        - **HDBSCAN** was chosen to see whether dense groups emerge without
          assigning every document a topic. Minimum cluster size 45 and minimum
          samples 10 were fixed before this comparison. The fit found three
          groups and marked 8,228 training pairs as noise.
        - **K-means** was chosen to test a complete partition of the same corpus.
          The run used 20 groups and ten starts. This gives more distinct groups
          to inspect while keeping the comparison manageable.

        BERTopic joins documents within a cluster and uses c-TF-IDF to identify
        words that distinguish it from the other clusters. A shared tokenizer
        and English stop list make the two word lists comparable. Coverage
        varies by language. The MiniLM model card omits Swahili from its
        published language list. Pretraining may include NLI data or overlap
        with the competition text. The encoder was frozen and the topic
        models used no course labels or external NLI answers.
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
        ## Topic content and language

        Frequent words, representative pairs and class counts were used
        together. HDBSCAN topic 0 is broad and mixed. Topic 1 covers historical
        buildings and sites, with terms such as church and tower. Topic 2
        contains investment and GDP, supported by examples about saving.
        Its 18 entailments, 21 neutral pairs and 22 contradictions illustrate
        why a topic can describe content shared by all three NLI classes.

        K-means groups include administration, finance and landmarks. Language
        sometimes dominates the cluster. Topic 19, for example, contains 248
        Swahili pairs out of 282, while there are only 307 Swahili pairs in the
        training split. Representative documents help distinguish a shared
        subject from a language effect.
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
        ## Controlled classifier comparison

        The three fits use the Block 1 text, POS, sentence-pair and LaBSE
        features. The published configuration uses 128 hidden units, alpha
        0.0001 and seed 42. Every fitted feature transform learns from training
        rows. Each added column is a topic-membership indicator, including
        HDBSCAN noise. This makes the numeric topic IDs categorical.

        Adding columns changes the weight matrix dimensions, which can affect
        initialization even with a fixed seed. The internal early-stopping
        subset samples rows within training. The shared outer split keeps
        normalized premises apart.

        Accuracy and macro-F1 measure the final decisions. Confusion matrices
        show true classes in rows and predictions in columns. One-vs-rest ROC
        and AUROC use probabilities to check how well each class is ranked
        against the other classes.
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
        ## Error changes by topic

        The paired comparison matches predictions by ID. Counts are shown for
        each topic because one change can move the error rate of a small group
        substantially. Confidence intervals resample premise groups to reflect
        dependence among pairs with a repeated premise.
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
        The third lesson and first lesson disagree. HDBSCAN fixes the original
        model’s entailment decision. For “Pardon me” and “Excuse me,” HDBSCAN
        changes a correct entailment decision to contradiction. Both are in
        HDBSCAN topic 0.

        K-means fixes the abandoned-city example, where a city with shops and
        restaurants conflicts with a claim of long abandonment. In the cable
        example, the hypothesis adds a five-year duration that the premise
        does not establish. The original model calls it neutral; K-means
        changes the answer to contradiction.

        ## Interpretation

        The original MLP and the K-means variant each classified 1,509 validation
        pairs correctly. K-means changed which pairs it got right and scored
        slightly lower on macro-F1. HDBSCAN classified 1,507 correctly. Both
        paired intervals include zero. Most pairs share HDBSCAN’s noise
        indicator, limiting the variety of added information. Topic membership
        describes what a pair discusses; the NLI relation depends on what the
        sentences claim. The original MLP is the recommended competition entry
        at 58.113% recorded Kaggle accuracy. The topic variants were evaluated
        on local validation.
        [Block 2 file guide](README.md) · [Competition evidence](../block1/KAGGLE_FINAL_EVIDENCE.md).

        ## Reproduction

        The report reads saved outputs from the project checkout. Download the
        [official data](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)
        into the data directory as described in [Block 1](../block1/09_Block1_Team_Assessment.ipynb#reproduction).
        Its reproduction section also lists the exact LaBSE and POS inputs and
        the classifier environment. Both stages use the shared split and seed 42.

        - Classifiers: python -m block2.ayca_mlp_integration. This reads the
          archived Colab topic assignments and writes runs to artifacts/block2_mlp.
          Use --out block2/mlp_results to refresh the files read by the report.
        - Report: python -m block2.build_mlp_assessment with the notebook
          dependencies in requirements-block1.txt.
        - Topic fit: install [requirements-block2.txt](../requirements-block2.txt)
          in a separate environment. Run python -m block2.experiment embeddings
          and python -m block2.experiment topics. The MLP command accepts
          --topics artifacts/block2 for new assignments. The reported fits
          used the archived Colab assignments by ID.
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
