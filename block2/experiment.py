"""BERTopic comparison using the frozen Block 1 split and Random Forest.

Run stages separately so downloaded weights and expensive embeddings are cached.
Only topic IDs (one-hot encoded) are added to the original NLP representation.
Validation labels never fit embeddings, PCA, clustering, vocabulary or classifiers.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, normalized_mutual_info_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from block1.features import PairFeatures, ensure_pos_resources
from block1.experiment import load_data, sha, write_json

SEED = 42
MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
LABELS = ['entailment', 'neutral', 'contradiction']


def documents(frame):
    """One document per pair; markers keep the sentence roles explicit."""
    return ('Premise: ' + frame.premise_clean + '\nHypothesis: ' + frame.hypothesis_clean).tolist()


def load_split(data_dir='data'):
    train, _, _ = load_data(data_dir)
    selection = json.loads(Path('block1/refinement_results/deployment_selection.json').read_text())
    for name, digest in selection['source_sha256'].items():
        assert sha(Path(data_dir) / name) == digest
    manifest = pd.read_csv('preprocessing/split_manifest.csv').set_index('id').split
    assert manifest.index.is_unique and set(manifest.index) == set(train.id)
    tr = train[train.id.map(manifest).eq('train')].reset_index(drop=True)
    va = train[train.id.map(manifest).eq('validation')].reset_index(drop=True)
    assert (len(tr), len(va)) == (9667, 2453)
    assert set(tr.premise_group).isdisjoint(va.premise_group)
    for frame, key in [(tr, 'split_train_id_sha256'), (va, 'split_validation_id_sha256')]:
        assert hashlib.sha256('\n'.join(sorted(frame.id)).encode()).hexdigest() == selection[key]
    return tr, va, selection


def prepare_run(out, data_dir='data'):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va, selection = load_split(data_dir)
    plan = dict(seed=SEED, embedding_model=MODEL, embedding_revision=REVISION,
                document_unit='concatenated pair with role markers',
                corpus='all 15 languages; all original training and validation rows',
                training_rows=len(tr), validation_rows=len(va),
                unique_training_documents=len(set(documents(tr))),
                duplicate_policy='fit topics once per exact unique training pair; map assignments back to all rows',
                reducer=dict(kind='PCA', n_components=50, svd_solver='randomized', random_state=SEED),
                hdbscan=dict(min_cluster_size=45, min_samples=10, metric='euclidean', prediction_data=True),
                kmeans=dict(n_clusters=20, n_init=10, random_state=SEED),
                topic_encoding='training-fitted one-hot; unknown validation IDs become zero; -1 is an outlier category',
                rf=selection['spec']['params'], source_sha256=selection['source_sha256'],
                validation_used_for_tuning=False,
                prior_training_caveat='Frozen public paraphrase embedding model; prior NLI training or competition overlap cannot be ruled out. No NLI fine-tuning or external answers are used here.')
    path = out / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8')) == plan, 'Use a fresh output directory for a changed plan.'
    else:
        write_json(path, plan)
    pd.crosstab(tr.language, tr.label).to_csv(out / 'training_language_class_counts.csv')
    pd.crosstab(va.language, va.label).to_csv(out / 'validation_language_class_counts.csv')
    return out, tr, va, selection


def embeddings(out, data_dir='data'):
    out, tr, va, _ = prepare_run(out, data_dir)
    cache = out / 'embeddings.npz'
    if cache.exists():
        print('Reusing embeddings verified against frozen plan.', flush=True)
        return
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(6)
    started = time.perf_counter()
    # Encode with frozen weights. Validation is inference only, never training.
    encoder = SentenceTransformer(MODEL, revision=REVISION, device='cpu', trust_remote_code=False)
    train_docs, val_docs = documents(tr), documents(va)
    unique = list(dict.fromkeys(train_docs))
    all_docs = list(dict.fromkeys(unique + val_docs))
    vectors = encoder.encode(all_docs, batch_size=48, show_progress_bar=True,
                             convert_to_numpy=True, normalize_embeddings=True)
    lookup = {doc: i for i, doc in enumerate(all_docs)}
    a = vectors[[lookup[d] for d in unique]]
    b = vectors[[lookup[d] for d in val_docs]]
    # This second tokenization only counts truncation. Untruncated tokens are
    # never forwarded through the encoder; encode() above enforces its limit.
    lengths = encoder.tokenizer(all_docs, truncation=False, return_length=True, verbose=False)['length']
    unique_lookup = {doc: i for i, doc in enumerate(unique)}
    np.savez_compressed(cache, training=a, validation=b,
                        train_inverse=np.array([unique_lookup[d] for d in train_docs]))
    write_json(out / 'embedding_execution.json', dict(model=MODEL, revision=REVISION,
               dimensions=int(vectors.shape[1]), unique_training_documents=len(unique),
               encoded_unique_documents=len(all_docs), max_sequence_length=encoder.max_seq_length,
               truncated_document_count=sum(n > encoder.max_seq_length for n in lengths),
               seconds=time.perf_counter()-started, cache_sha256=sha(cache)))
    print('Embeddings complete', flush=True)


def topics(out, data_dir='data'):
    out, tr, va, _ = prepare_run(out, data_dir)
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from hdbscan import HDBSCAN
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import CountVectorizer
    bundle = np.load(out / 'embeddings.npz')
    assert sha(out / 'embeddings.npz') == json.loads((out / 'embedding_execution.json').read_text())['cache_sha256']
    train_docs = documents(tr)
    unique = list(dict.fromkeys(train_docs))
    inverse = bundle['train_inverse']
    first_occurrence = {}
    for i, doc in enumerate(train_docs):
        first_occurrence.setdefault(doc, i)
    first = np.array([first_occurrence[d] for d in unique])
    started = time.perf_counter()
    # Both clustering algorithms receive exactly the same train-fitted projection.
    reducer = PCA(n_components=50, svd_solver='randomized', random_state=SEED)
    with threadpool_limits(limits=4):
        a = reducer.fit_transform(bundle['training'])
        b = reducer.transform(bundle['validation'])
    joblib.dump(reducer, out / 'pca.joblib')
    pca_seconds = time.perf_counter()-started
    models = {
        'HDBSCAN': HDBSCAN(min_cluster_size=45, min_samples=10, metric='euclidean',
                           prediction_data=True, core_dist_n_jobs=2),
        'KMeans': KMeans(n_clusters=20, n_init=10, random_state=SEED),
    }
    summaries = []
    for name, clusterer in models.items():
        if (out / f'{name}_topic_summary.json').exists():
            summaries.append(json.loads((out / f'{name}_topic_summary.json').read_text()))
            continue
        t = time.perf_counter()
        # A small fixed stop list affects topic words only. The Block 1 feature
        # extractor remains byte-for-byte unchanged and retains negation.
        stop = 'the a an and of to in is are was were on for with as at it this that premise hypothesis'.split()
        vectorizer = CountVectorizer(ngram_range=(1, 1), token_pattern=r'(?u)\b\w+\b',
                                     min_df=1, max_features=20000, stop_words=stop)
        model = BERTopic(embedding_model=None, umap_model=BaseDimensionalityReduction(),
                         hdbscan_model=clusterer, vectorizer_model=vectorizer,
                         calculate_probabilities=False, verbose=True)
        with threadpool_limits(limits=4):
            assigned, _ = model.fit_transform(unique, embeddings=a)
            val_topic, _ = model.transform(documents(va), embeddings=b)
        train_topic = np.array(assigned)[inverse]
        val_topic = np.asarray(val_topic, dtype=int)
        np.savez_compressed(out / f'{name}_topics.npz', training=train_topic, validation=val_topic)
        info = model.get_topic_info()
        info.to_csv(out / f'{name}_topic_info.csv', index=False)
        words = {str(k): model.get_topic(int(k)) for k in info.Topic}
        representatives = {str(k): model.get_representative_docs(int(k)) for k in info.Topic}
        write_json(out / f'{name}_topic_words.json', words)
        write_json(out / f'{name}_representative_documents.json', representatives)
        for split, frame, assignment in [('train', tr, train_topic), ('validation', va, val_topic)]:
            rows = frame[['id', 'language', 'label', 'premise', 'hypothesis']].copy()
            rows['topic'] = assignment
            rows.to_csv(out / f'{name}_{split}_assignments.csv', index=False)
            pd.crosstab(rows.topic, rows.label).to_csv(out / f'{name}_{split}_topic_class_counts.csv')
            pd.crosstab(rows.topic, rows.language).to_csv(out / f'{name}_{split}_topic_language_counts.csv')
        summary = dict(algorithm=name, topic_count=int(sum(info.Topic >= 0)),
                       outlier_unique_training_fraction=float(np.mean(np.array(assigned) == -1)),
                       outlier_validation_fraction=float(np.mean(val_topic == -1)),
                       language_nmi_unique_training=normalized_mutual_info_score(tr.iloc[first].language, assigned),
                       class_nmi_unique_training=normalized_mutual_info_score(tr.iloc[first].label, assigned),
                       pca_seconds=pca_seconds, clustering_and_representation_seconds=time.perf_counter()-t,
                       pca_explained_variance=float(reducer.explained_variance_ratio_.sum()))
        write_json(out / f'{name}_topic_summary.json', summary)
        joblib.dump(model, out / f'{name}_topic_model.joblib', compress=3)
        summaries.append(summary)
        print('TOPIC SUMMARY', json.dumps(summary), flush=True)
    pd.DataFrame(summaries).to_csv(out / 'topic_comparison.csv', index=False)


def evaluate(name, y, prediction, probabilities, out, seconds):
    """ROC uses continuous class probabilities in the explicit 0/1/2 order."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    cm = confusion_matrix(y, prediction, labels=[0, 1, 2])
    report = classification_report(y, prediction, labels=[0, 1, 2], target_names=LABELS,
                                   output_dict=True, zero_division=0)
    aucs, curves = {}, []
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, label in enumerate(LABELS):
        binary = (np.asarray(y) == k).astype(int)
        if len(np.unique(binary)) < 2:
            aucs[label] = None
            continue
        aucs[label] = roc_auc_score(binary, probabilities[:, k])
        fpr, tpr, _ = roc_curve(binary, probabilities[:, k])
        ax.plot(fpr, tpr, label=f'{label}: {aucs[label]:.3f}')
        curves.extend(dict(label=label, fpr=x, tpr=z) for x, z in zip(fpr, tpr))
    ax.plot([0, 1], [0, 1], '--', color='grey')
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title=name+' — validation ROC')
    ax.legend(); fig.tight_layout(); fig.savefig(out / f'{name}_roc.png', dpi=150); plt.close(fig)
    pd.DataFrame(curves).to_csv(out / f'{name}_roc_points.csv', index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, colorbar=False)
    ax.set_title(name); fig.tight_layout(); fig.savefig(out / f'{name}_confusion_matrix.png', dpi=150); plt.close(fig)
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(out / f'{name}_confusion_matrix.csv')
    write_json(out / f'{name}_classification_report.json', report)
    write_json(out / f'{name}_auroc.json', aucs)
    return dict(experiment=name, accuracy=accuracy_score(y, prediction),
                macro_f1=f1_score(y, prediction, average='macro'),
                macro_auroc=float(np.mean([v for v in aucs.values() if v is not None])),
                fit_predict_seconds=seconds)


def classify(out, data_dir='data'):
    out, tr, va, selection = prepare_run(out, data_dir)
    if (out / 'environment.json').exists() and (out / 'integration_results.csv').exists():
        retained = pd.read_csv(out / 'integration_results.csv')
        assert set(retained.experiment) == {'baseline', 'HDBSCAN', 'KMeans'}
        for name in retained.experiment:
            rows = pd.read_csv(out / f'{name}_validation_predictions.csv')
            assert rows.id.tolist() == va.id.tolist() and rows.label.tolist() == va.label.tolist()
            assert np.allclose(rows[[f'probability_{k}' for k in range(3)]].sum(axis=1), 1)
        print('Reusing completed controlled comparison; validation IDs and probabilities checked.', flush=True)
        return
    ensure_pos_resources()
    t = time.perf_counter()
    with threadpool_limits(limits=2):
        features = PairFeatures(mode='selected', include_pos=True)
        a = features.fit_transform(tr, tr.label)
        b = features.transform(va)
    feature_seconds = time.perf_counter()-t
    results = []
    baseline_prediction = None
    for name in ['baseline', 'HDBSCAN', 'KMeans']:
        aa, bb = a, b
        if name != 'baseline':
            topic = np.load(out / f'{name}_topics.npz')
            # IDs are categories, not an ordered numerical feature. KMeans does
            # not supply membership probabilities; neither arm assumes it does.
            onehot = OneHotEncoder(handle_unknown='ignore', dtype=np.float32)
            extra_a = onehot.fit_transform(topic['training'].reshape(-1, 1))
            extra_b = onehot.transform(topic['validation'].reshape(-1, 1))
            aa = sparse.hstack([a, extra_a], format='csr')
            bb = sparse.hstack([b, extra_b], format='csr')
            joblib.dump(onehot, out / f'{name}_topic_encoder.joblib')
        t = time.perf_counter()
        model = RandomForestClassifier(random_state=SEED, n_jobs=2, **selection['spec']['params'])
        with threadpool_limits(limits=2):
            model.fit(aa, tr.label)
            probabilities = model.predict_proba(bb)
            prediction = model.classes_[probabilities.argmax(axis=1)]
        elapsed = time.perf_counter()-t
        assert list(model.classes_) == [0, 1, 2]
        if name == 'baseline':
            baseline_prediction = prediction.copy()
            digest = hashlib.sha256(pd.DataFrame({'id': va.id, 'prediction': prediction}).to_csv(index=False, lineterminator='\n').encode()).hexdigest()
            assert digest == selection['validation_prediction_sha256'], 'Baseline must reproduce Block 1 before comparing topics.'
        result = evaluate(name, va.label, prediction, probabilities, out, elapsed)
        result.update(shared_feature_seconds=feature_seconds, feature_count=aa.shape[1],
                      topic_importance=float(model.feature_importances_[a.shape[1]:].sum()))
        rows = va[['id', 'language', 'label', 'premise', 'hypothesis']].copy()
        rows['prediction'] = prediction
        for k in [0, 1, 2]:
            rows[f'probability_{k}'] = probabilities[:, k]
        rows.to_csv(out / f'{name}_validation_predictions.csv', index=False)
        rows[rows.label != rows.prediction].to_csv(out / f'{name}_errors.csv', index=False)
        language_rows = []
        for language, group in rows.groupby('language'):
            language_rows.append(dict(language=language, n=len(group),
                accuracy=accuracy_score(group.label, group.prediction),
                macro_f1=f1_score(group.label, group.prediction, labels=[0, 1, 2], average='macro', zero_division=0)))
        pd.DataFrame(language_rows).to_csv(out / f'{name}_language_metrics.csv', index=False)
        if name != 'baseline':
            rows['topic'] = topic['validation']
            rows['baseline_wrong'] = baseline_prediction != va.label.to_numpy()
            rows['with_topics_wrong'] = prediction != va.label.to_numpy()
            error_table = rows.groupby('topic').agg(n=('id', 'size'), baseline_errors=('baseline_wrong', 'sum'), topic_errors=('with_topics_wrong', 'sum'))
            error_table['baseline_error_rate'] = error_table.baseline_errors / error_table.n
            error_table['topic_error_rate'] = error_table.topic_errors / error_table.n
            error_table.to_csv(out / f'{name}_validation_errors_by_topic.csv')
            rows.to_csv(out / f'{name}_validation_topic_predictions.csv', index=False)
        results.append(result)
        pd.DataFrame(results).to_csv(out / 'integration_results.csv', index=False)
        print('CLASSIFIER RESULT', json.dumps(result), flush=True)
        joblib.dump(model, out / f'{name}_training_only_classifier.joblib', compress=3)
    joblib.dump(features, out / 'training_only_nlp_features.joblib', compress=3)
    packages = ['numpy', 'pandas', 'scikit-learn', 'scipy', 'nltk', 'torch', 'bertopic',
                'sentence-transformers', 'transformers', 'hdbscan', 'umap-learn']
    write_json(out / 'environment.json', dict(python=platform.python_version(),
               packages={p: importlib.metadata.version(p) for p in packages},
               code_sha256={str(p): sha(p) for p in [Path('block2/experiment.py'), Path('block1/features.py')]},
               source_git_head=__import__('subprocess').check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'embeddings', 'topics', 'classify', 'all'])
    parser.add_argument('--out', default='artifacts/block2')
    parser.add_argument('--data-dir', default='data')
    args = parser.parse_args()
    stages = {'prepare': prepare_run, 'embeddings': embeddings, 'topics': topics, 'classify': classify}
    for stage in (list(stages) if args.stage == 'all' else [args.stage]):
        stages[stage](args.out, args.data_dir)
