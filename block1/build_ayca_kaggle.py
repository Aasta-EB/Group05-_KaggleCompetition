"""Build a self-contained Kaggle notebook that trains RF240, never copies predictions."""
import json
from pathlib import Path
import nbformat

ROOT=Path(__file__).resolve().parents[1]


def build():
    old=nbformat.read(ROOT/'block1/05_Kaggle_Offline_Submission.ipynb',as_version=4)
    bootstrap=next(c.source for c in old.cells if c.cell_type=='code')
    definitions=(ROOT/'block1/ayca_transfer_results/ayca_feature_definitions.py').read_text(encoding='utf-8')
    plan=json.loads((ROOT/'block1/ayca_transfer_results/plan.json').read_text())
    imports='''from pathlib import Path
import json, hashlib, html, re, unicodedata, pickle, platform, time
from collections import Counter
import numpy as np
import pandas as pd
import sklearn, scipy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
SEED=42
MLP_TFIDF_MAX=10000
'''
    body='''
started=time.perf_counter()
out=Path('/kaggle/working')
inputs=Path('/kaggle/input')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,value): (out/name).write_text(json.dumps(value,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
def find(name):
    matches=list(inputs.rglob(name))
    assert matches, 'Missing input: '+name
    return matches[0]
cache_paths={n:find(n) for n in ['pos_cache.pkl','labse_embeddings.npz','split_manifest.csv']}
for name,digest in EXPECTED_CACHES.items():
    assert sha(cache_paths[Path(name).name])==digest, 'Frozen cache changed: '+name
class BuiltinsOnly(pickle.Unpickler):
    def find_class(self,module,name): raise pickle.UnpicklingError('Unexpected cached class')
with cache_paths['pos_cache.pkl'].open('rb') as f: pos_cache=BuiltinsOnly(f).load()
cache=np.load(cache_paths['labse_embeddings.npz'],allow_pickle=True)
EMB_STORE={'labse':(cache['emb'].astype(np.float32),{t:i for i,t in enumerate(cache['texts'])})}
data_dir=next(p.parent for p in inputs.rglob('train.csv') if all((p.parent/n).exists() for n in ['test.csv','sample_submission.csv']))
for name,digest in EXPECTED_DATA.items(): assert sha(data_dir/name)==digest, 'Official data changed: '+name
train,test,sample=[pd.read_csv(data_dir/n) for n in ['train.csv','test.csv','sample_submission.csv']]
assert len(train)==12120 and len(test)==5195 and all(f.id.is_unique for f in [train,test,sample])
assert set(train.id).isdisjoint(test.id) and set(train.label)=={0,1,2}
manifest=pd.read_csv(cache_paths['split_manifest.csv']).set_index('id').split
assert set(manifest.index)==set(train.id)
for df in [train,test]:
    for role in ['premise','hypothesis']: df[role+'_clean']=df[role].map(clean_text)
    df['group']=df.premise.map(premise_group_key)
features=pair_features(train)
NUM_COLS=list(features)
TEXT_COLS=['premise_clean','hypothesis_clean']
train[NUM_COLS]=features
test[NUM_COLS]=pair_features(test).reindex(columns=NUM_COLS,fill_value=0)
cols=TEXT_COLS+['lang_abv']+NUM_COLS
tr=train[train.id.map(manifest).eq('train')].reset_index(drop=True)
va=train[train.id.map(manifest).eq('validation')].reset_index(drop=True)
assert (len(tr),len(va))==(9667,2453) and set(tr.group).isdisjoint(va.group)
def model():
    return Pipeline([('features',mlp_features(True)),('clf',RandomForestClassifier(n_estimators=240,min_samples_leaf=2,max_features='sqrt',random_state=42,n_jobs=2))])
with threadpool_limits(limits=2):
    # Validate on the same saved examples before the final all-data refit.
    fitted=model().fit(tr[cols],tr.label)
    probabilities=fitted.predict_proba(va[cols]); pred=fitted.classes_[probabilities.argmax(axis=1)]
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1),1)
    validation=va[['id','label','language']].assign(prediction=pred)
    for k in range(3): validation['probability_'+str(k)]=probabilities[:,k]
    validation.to_csv(out/'platform_validation_predictions.csv',index=False)
    metrics={'accuracy':accuracy_score(va.label,pred),'macro_f1':f1_score(va.label,pred,average='macro'),
        'classification_report':classification_report(va.label,pred,output_dict=True,zero_division=0),
        'confusion_matrix':confusion_matrix(va.label,pred).tolist(),'local_reference_accuracy':0.5739910313901345}
    save('platform_validation.json',metrics)
    print('PLATFORM VALIDATION',json.dumps(metrics),flush=True)
    # Learn vocabulary, PCA and forest again using all labelled examples.
    final=model().fit(train[cols],train.label)
    predictions=final.predict(test[cols])
    submission=sample[['id']].merge(pd.DataFrame({'id':test.id,'prediction':predictions}),on='id',validate='one_to_one')
    assert submission.id.equals(sample.id) and len(submission)==5195 and submission.prediction.isin([0,1,2]).all()
    submission.to_csv(out/'submission.csv',index=False)
    provenance={'pipeline':'Hamdi RF240 + Ayca MLP/LaBSE features','feature_source_version':379906921,
        'n_estimators':240,'min_samples_leaf':2,'max_features':'sqrt','seed':42,'training_rows':12120,'test_rows':5195,
        'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,
        'submission_sha256':sha(out/'submission.csv'),'local_submission_sha256':LOCAL_SUBMISSION_HASH,
        'identical_to_local':sha(out/'submission.csv')==LOCAL_SUBMISSION_HASH,'seconds':time.perf_counter()-started,
        'no_test_labels_or_predictions_used_as_inputs':True}
    save('platform_provenance.json',provenance)
    assert provenance['seconds']<7200
    print('FULL REFIT',json.dumps(provenance),flush=True)
'''
    data=json.loads((ROOT/'block1/results/data_quality.json').read_text())['source_sha256']
    caches={k:v for k,v in plan['original_sha256'].items() if k.startswith('cache/')}
    full=json.loads((ROOT/'block1/ayca_transfer_results/full_fit.json').read_text())
    script=imports+definitions+'\nEXPECTED_CACHES='+repr(caches)+'\nEXPECTED_DATA='+repr(data)+'\nLOCAL_SUBMISSION_HASH='+repr(full['submission_sha256'])+'\n'+body
    write="script = "+repr(script)+"\n(Path(SOURCE_ROOT)/'run_transfer.py').write_text(script, encoding='utf-8')\n"
    run='''child_env=os.environ.copy()
child_env['PYTHONPATH']=str(DEPS.resolve())
child_env['PYTHONNOUSERSITE']='1'
subprocess.run([sys.executable,str(Path(SOURCE_ROOT)/'run_transfer.py')],env=child_env,check=True)
print((OUTPUT/'platform_validation.json').read_text())
print((OUTPUT/'platform_provenance.json').read_text())
# Keep the output small; pinned wheels remain available from the attached input.
if DEPS.exists(): shutil.rmtree(DEPS)
'''
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('''# Hamdi RF240 with Ayça’s MLP + LaBSE features

We keep Hamdi's forest settings fixed to test Ayça's representation. Features:
separate premise/hypothesis word and character TF-IDF, Stanza pair/POS features,
language one-hot and frozen LaBSE pair vectors with training-only whitened PCA.
Feature code and caches: Ayça Görgülü, notebook version 379906921.

This notebook trains on Kaggle and generates all 5,195 test predictions itself.
Attach official competition data, Ayça's notebook outputs, and UCLM Block1 Offline
Runtime. It reads only POS/embedding caches and the split manifest from her outputs;
her submission.csv is never read. No Internet or GPU is needed.

The saved split has 9,667 training / 2,453 validation rows. Vocabulary, scaling,
PCA and classifier are fitted on training only for validation; the final refit
uses all 12,120 labelled rows. Fixed seed 42, RF240, leaf size 2, sqrt sampling.
No new tuning uses validation or Kaggle scores. Local results: Accuracy 57.3991%,
Macro-F1 56.9115%. Validation has been viewed before; it is not a new blind test.
Swahili has no Stanza tags. Frozen pretrained-model overlap is not ruled out.
The complete Block 1 comparison and Block 2 remain in Hamdi-Branch on GitHub.
'''), nbformat.v4.new_code_cell(bootstrap),nbformat.v4.new_code_cell(write),nbformat.v4.new_code_cell(run)],
        metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
    target=ROOT/'block1/07_Kaggle_RF_Ayca_Features.ipynb'
    nbformat.write(nb,target)
    print(target)

if __name__=='__main__': build()
