"""Random Forest 240 on Ayça's exact MLP+LaBSE feature pipeline.

Run with ``python -m block1.ayca_transfer`` from the repository root.
Frozen POS/LaBSE caches are reused; every learned transform is refitted
inside each training fold. Validation never selects settings in this run.
"""
import ast
import hashlib
import html
import json
import pickle
import platform
import re
import shutil
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'artifacts/ayca_transfer'
OUT = ROOT / 'block1/ayca_transfer_results'
LABELS = ['entailment', 'neutral', 'contradiction']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False,
        default=lambda x: x.item() if hasattr(x, 'item') else str(x)), encoding='utf-8')


def prepare_inputs():
    """Keep the downloaded originals outside Git, with checksums for provenance."""
    INPUT.mkdir(parents=True, exist_ok=True)
    downloads = Path.home() / 'Dropbox/PC/Downloads'
    for source, target in [('results.zip', 'kaggle_outputs.zip'),
                           ('group05-block1-mlp-histgb-labse.ipynb', 'ayca_original.ipynb')]:
        if not (INPUT / target).exists():
            shutil.copy2(downloads / source, INPUT / target)
    with zipfile.ZipFile(INPUT / 'kaggle_outputs.zip') as archive:
        for name in ['cache/pos_cache.pkl', 'cache/labse_embeddings.npz', 'cache/split_manifest.csv']:
            target = INPUT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(archive.read(name))


def source_namespace(export_path=None):
    """Reuse selected definitions verbatim, without running setup/download cells."""
    notebook = json.loads((INPUT / 'ayca_original.ipynb').read_text(encoding='utf-8'))
    source = '\n\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    definitions = {'normalize', 'clean_text', 'premise_group_key', 'units', 'has_negation',
        'numbers', 'unit_count', 'pair_row', 'pair_features', 'LabsePairFeatures',
        'tfidf_word', 'tfidf_char', 'labse_block', 'mlp_features', 'mlp_labse_block'}
    constants = {'NO_SPACE_LANGS', 'NEGATION', 'UPOS', 'CONTENT_POS', 'NEW_POS'}
    selected = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definitions:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets):
            selected.append(node)
    assert definitions == {n.name for n in selected if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    extracted = ast.unparse(ast.Module(body=selected, type_ignores=[])) + '\n'
    if export_path is not None:
        # This file contains only credited feature definitions.
        export_path.write_text(
            '# Feature definitions by Ayça Görgülü, Kaggle version 379906921.\n' + extracted, encoding='utf-8')
    ns = dict(globals(), SEED=42, MLP_TFIDF_MAX=10000)
    exec(compile(extracted, 'ayca_feature_definitions.py', 'exec'), ns)
    # POS cache contains only tuples/lists/strings. Reject custom pickle classes.
    class BuiltinsOnly(pickle.Unpickler):
        def find_class(self, module, name):
            raise pickle.UnpicklingError(f'Unexpected cached class: {module}.{name}')
    with (INPUT / 'cache/pos_cache.pkl').open('rb') as f:
        ns['pos_cache'] = BuiltinsOnly(f).load()
    cache = np.load(INPUT / 'cache/labse_embeddings.npz', allow_pickle=True)
    ns['EMB_STORE'] = {'labse': (cache['emb'].astype(np.float32),
                                {t: i for i, t in enumerate(cache['texts'])})}
    return ns


def model(ns):
    return Pipeline([('features', ns['mlp_features'](True)),
        ('clf', RandomForestClassifier(n_estimators=240, min_samples_leaf=2,
                max_features='sqrt', random_state=42, n_jobs=2))])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    prepare_inputs()
    save('plan.json', {'source': 'https://www.kaggle.com/code/ayagrgl/group05-block1-mlp-histgb-labse?scriptVersionId=379906921',
        'experiment': 'Fixed RF240 on exact Ayca MLP+LaBSE representation; no new hyperparameter search.',
        'settings': {'n_estimators':240, 'min_samples_leaf':2, 'max_features':'sqrt', 'random_state':42},
        'evaluation': 'Three saved training-only grouped folds; then one validation evaluation; full refit for submission.',
        'limitation': 'Shared validation was previously viewed. This is not a new blind holdout. Frozen pretrained cache provenance comes from teammate notebook.',
        'original_sha256': {n:sha(INPUT/n) for n in ['ayca_original.ipynb','kaggle_outputs.zip','cache/pos_cache.pkl','cache/labse_embeddings.npz']}})
    ns = source_namespace(export_path=OUT / 'ayca_feature_definitions.py')
    train, test, sample = [pd.read_csv(ROOT/'data'/n) for n in ['train.csv','test.csv','sample_submission.csv']]
    assert len(train)==12120 and len(test)==5195 and train.id.is_unique and test.id.is_unique
    manifest = pd.read_csv(ROOT/'preprocessing/split_manifest.csv').set_index('id').split
    cached_manifest = pd.read_csv(INPUT/'cache/split_manifest.csv').set_index('id').split
    assert manifest.sort_index().equals(cached_manifest.sort_index())
    for df in [train,test]:
        for col in ['premise','hypothesis']:
            df[col+'_clean'] = df[col].map(ns['clean_text'])
        df['group'] = df.premise.map(ns['premise_group_key'])
    # Fixed POS tags and frozen embeddings do not learn from these labels.
    numeric = ns['pair_features'](train)
    num_cols = list(numeric)
    ns.update(NUM_COLS=num_cols, TEXT_COLS=['premise_clean','hypothesis_clean'])
    for df, features in [(train,numeric), (test,ns['pair_features'](test).reindex(columns=num_cols,fill_value=0))]:
        df[num_cols] = features
        assert np.isfinite(df[num_cols].to_numpy()).all()
    cols = ns['TEXT_COLS'] + ['lang_abv'] + num_cols
    tr=train[train.id.map(manifest).eq('train')].reset_index(drop=True)
    va=train[train.id.map(manifest).eq('validation')].reset_index(drop=True)
    assert len(tr)==9667 and len(va)==2453 and set(tr.group).isdisjoint(va.group)
    folds=pd.read_csv(ROOT/'block1/results/cv_fold_manifest.csv').set_index('id').fold
    assert set(folds.index)==set(tr.id)
    cv=[]
    with threadpool_limits(limits=2):
        for fold in sorted(folds.unique()):
            held=tr.id.map(folds).eq(fold)
            a,b=tr[~held],tr[held]
            assert set(a.group).isdisjoint(b.group)
            started=perf_counter()
            pipe=model(ns).fit(a[cols],a.label)
            pred=pipe.predict(b[cols])
            cv.append(dict(fold=int(fold), accuracy=accuracy_score(b.label,pred), macro_f1=f1_score(b.label,pred,average='macro'),seconds=perf_counter()-started))
            pd.DataFrame(cv).to_csv(OUT/'cv_results.csv',index=False)
            print('CV',cv[-1],flush=True)
        started=perf_counter()
        pipe=model(ns).fit(tr[cols],tr.label)
        proba=pipe.predict_proba(va[cols]); pred=pipe.classes_[proba.argmax(axis=1)]
        metrics=dict(accuracy=accuracy_score(va.label,pred),macro_f1=f1_score(va.label,pred,average='macro'),
            macro_roc_auc=roc_auc_score(va.label,proba,multi_class='ovr',average='macro'),seconds=perf_counter()-started,
            cv_accuracy_mean=float(np.mean([r['accuracy'] for r in cv])),
            cv_macro_f1_mean=float(np.mean([r['macro_f1'] for r in cv])), features=pipe.named_steps['features'].transform(tr[cols].head(1)).shape[1],
            pos_coverage_train=float(tr.pos_available.mean()),python=platform.python_version(),sklearn=sklearn.__version__)
        save('metrics.json',metrics)
        save('classification_report.json',classification_report(va.label,pred,target_names=LABELS,output_dict=True,zero_division=0))
        predictions=va[['id','label','language']].assign(prediction=pred)
        for k in range(3): predictions[f'probability_{k}']=proba[:,k]
        predictions.to_csv(OUT/'validation_predictions.csv',index=False)
        predictions[predictions.label.ne(predictions.prediction)].to_csv(OUT/'errors.csv',index=False)
        predictions.groupby('language').apply(lambda g:pd.Series({'n':len(g),'accuracy':accuracy_score(g.label,g.prediction),'macro_f1':f1_score(g.label,g.prediction,average='macro')}),include_groups=False).to_csv(OUT/'language_metrics.csv')
        cm=confusion_matrix(va.label,pred,labels=[0,1,2])
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/'confusion_matrix.csv')
        ConfusionMatrixDisplay(cm,display_labels=LABELS).plot(cmap='Blues'); plt.tight_layout(); plt.savefig(OUT/'confusion_matrix.png'); plt.close()
        print('VALIDATION',metrics,flush=True)
        started=perf_counter()
        final=model(ns).fit(train[cols],train.label)
        test_pred=final.predict(test[cols])
        submission=sample[['id']].merge(pd.DataFrame({'id':test.id,'prediction':test_pred}),on='id',validate='one_to_one')
        assert submission.prediction.isin([0,1,2]).all() and submission.id.equals(sample.id)
        submission.to_csv(OUT/'submission.csv',index=False)
        save('full_fit.json',{'rows':len(train),'seconds':perf_counter()-started,'submission_sha256':sha(OUT/'submission.csv'),'submitted_to_kaggle':False})
        print('DONE',flush=True)


if __name__ == '__main__':
    run()
