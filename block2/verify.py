"""Independently recompute the reported metrics from retained predictions."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from block1.experiment import write_json, sha
from block2.experiment import load_split, LABELS


def verify(out='artifacts/block2', data_dir='data', replay_models=False):
    out = Path(out)
    tr, va, selection = load_split(data_dir)
    results = pd.read_csv(out / 'integration_results.csv').set_index('experiment')
    assert set(results.index) == {'baseline', 'HDBSCAN', 'KMeans'}
    for name in results.index:
        rows = pd.read_csv(out / f'{name}_validation_predictions.csv')
        assert rows.id.tolist() == va.id.tolist()
        assert rows.label.tolist() == va.label.tolist()
        if name == 'baseline':
            digest = hashlib.sha256(rows[['id', 'prediction']].to_csv(index=False, lineterminator='\n').encode()).hexdigest()
            assert digest == selection['validation_prediction_sha256']
        p = rows[[f'probability_{k}' for k in range(3)]].to_numpy()
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        assert np.allclose(p.sum(axis=1), 1)
        assert np.array_equal(p.argmax(axis=1), rows.prediction)
        expected = results.loc[name]
        assert np.isclose(accuracy_score(rows.label, rows.prediction), expected.accuracy)
        assert np.isclose(f1_score(rows.label, rows.prediction, average='macro'), expected.macro_f1)
        auc = [roc_auc_score(rows.label.eq(k), p[:, k]) for k in range(3)]
        assert np.isclose(np.mean(auc), expected.macro_auroc)
        saved_auc = json.loads((out / f'{name}_auroc.json').read_text())
        assert all(np.isclose(auc[k], saved_auc[label]) for k, label in enumerate(LABELS))
        cm = pd.read_csv(out / f'{name}_confusion_matrix.csv', index_col=0).to_numpy()
        assert np.array_equal(cm, confusion_matrix(rows.label, rows.prediction, labels=[0, 1, 2]))
    for name in ['HDBSCAN', 'KMeans']:
        training = pd.read_csv(out / f'{name}_train_assignments.csv')
        validation = pd.read_csv(out / f'{name}_validation_assignments.csv')
        assert training.id.tolist() == tr.id.tolist() and validation.id.tolist() == va.id.tolist()
        for split, expected in [('train', len(tr)), ('validation', len(va))]:
            for kind in ['class', 'language']:
                counts = pd.read_csv(out / f'{name}_{split}_topic_{kind}_counts.csv', index_col=0)
                assert counts.to_numpy().sum() == expected
        errors = pd.read_csv(out / f'{name}_validation_errors_by_topic.csv')
        assert errors.n.sum() == len(va)
        assert errors.topic_errors.sum() == (pd.read_csv(out / f'{name}_validation_predictions.csv').eval('label != prediction')).sum()
    checks = dict(training_rows=len(tr), validation_rows=len(va), original_split_verified=True,
                  metrics_recomputed_from_continuous_probabilities=True,
                  confusion_matrices_and_topic_counts_verified=True,
                  baseline_matches_block1=True,
                  results_sha256=sha(out / 'integration_results.csv'),
                  embedding_cache_sha256=sha(out / 'embeddings.npz'))
    if replay_models:
        import joblib
        from scipy import sparse
        from threadpoolctl import threadpool_limits
        from block2.experiment import documents
        features = joblib.load(out / 'training_only_nlp_features.joblib')
        matrix = features.transform(va)
        with threadpool_limits(limits=2):
            projection = joblib.load(out / 'pca.joblib').transform(np.load(out / 'embeddings.npz')['validation'])
            for name in results.index:
                extended = matrix
                if name != 'baseline':
                    model = joblib.load(out / f'{name}_topic_model.joblib')
                    predicted_topics, _ = model.transform(documents(va), embeddings=projection)
                    assert np.array_equal(predicted_topics, np.load(out / f'{name}_topics.npz')['validation'])
                    encoder = joblib.load(out / f'{name}_topic_encoder.joblib')
                    extended = sparse.hstack([matrix, encoder.transform(np.asarray(predicted_topics).reshape(-1, 1))], format='csr')
                classifier = joblib.load(out / f'{name}_training_only_classifier.joblib')
                expected = pd.read_csv(out / f'{name}_validation_predictions.csv')
                assert np.allclose(classifier.predict_proba(extended), expected[[f'probability_{k}' for k in range(3)]], atol=1e-12)
        checks['saved_topic_models_and_all_classifier_probabilities_replayed'] = True
    elif (out / 'verification.json').exists():
        previous = json.loads((out / 'verification.json').read_text())
        if previous.get('results_sha256') == checks['results_sha256']:
            checks['saved_topic_models_and_all_classifier_probabilities_replayed'] = previous.get('saved_topic_models_and_all_classifier_probabilities_replayed', False)
    write_json(out / 'verification.json', checks)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='artifacts/block2')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--replay-models', action='store_true')
    args = parser.parse_args()
    verify(args.out, args.data_dir, args.replay_models)
