"""Run fixed, training-only model selection and then one validation comparison."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import scipy
import nltk
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits

from .features import SEED, PairFeatures, prepare, ensure_pos_resources

LABELS = ['entailment', 'neutral', 'contradiction']

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=lambda x: x.item() if hasattr(x,'item') else str(x)), encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_data(data_dir):
    data_dir = Path(data_dir)
    train, test, sample = [pd.read_csv(data_dir / n) for n in ['train.csv','test.csv','sample_submission.csv']]
    assert train.shape == (12120,6) and test.shape == (5195,5) and sample.shape == (5195,2)
    assert list(train.columns) == ['id','premise','hypothesis','lang_abv','language','label']
    assert list(test.columns) == ['id','premise','hypothesis','lang_abv','language']
    assert list(sample.columns) == ['id','prediction']
    assert all(f.id.is_unique and f.id.notna().all() for f in [train,test,sample])
    assert set(train.label) == {0,1,2} and train.language.nunique() == test.language.nunique() == 15
    assert set(train.id).isdisjoint(test.id) and set(sample.id) == set(test.id)
    assert train[['label','lang_abv','language']].notna().all().all()
    assert test[['lang_abv','language']].notna().all().all()
    return prepare(train), prepare(test), sample

def audit_and_split(train, test, data_dir, root, out):
    manifest = pd.read_csv(root / 'preprocessing/split_manifest.csv')
    assert manifest.id.is_unique and set(manifest.id) == set(train.id)
    assert set(manifest.split) == {'train','validation'}
    splits = manifest.set_index('id').split
    tr = train.loc[train.id.map(splits).eq('train')].reset_index(drop=True)
    va = train.loc[train.id.map(splits).eq('validation')].reset_index(drop=True)
    i,j = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(train,groups=train.premise_group))
    assert set(tr.id) == set(train.iloc[i].id) and set(va.id) == set(train.iloc[j].id)
    assert len(tr)==9667 and len(va)==2453 and set(tr.premise_group).isdisjoint(va.premise_group)
    data_out = out / 'prepared'; data_out.mkdir(exist_ok=True)
    for name, frame in [('train',tr),('validation',va),('test',test)]:
        frame.to_csv(data_out / f'{name}_clean.csv',index=False)
    manifest.to_csv(out / 'split_manifest.csv', index=False)
    distribution = pd.crosstab(train.language, train.id.map(splits))
    distribution.to_csv(out/'split_language_counts.csv')
    pd.crosstab(train.label, train.id.map(splits), normalize='columns').to_csv(out/'split_class_proportions.csv')
    report = {'source_sha256': {n:sha(Path(data_dir)/n) for n in ['train.csv','test.csv','sample_submission.csv']},
              'train_rows':len(train),'test_rows':len(test),'languages':15,
              'split_train':len(tr),'split_validation':len(va),'seed':SEED,
              'shared_manifest_sha256':sha(root/'preprocessing/split_manifest.csv'),
              'split_identical_to_shared':True,'exact_premise_overlap':0,
              'distinct_premises':train.premise_group.nunique(),
              'rows_in_repeated_premises':int(train.premise_group.duplicated(keep=False).sum()),
              'train_test_shared_premise_groups':len(set(train.premise_group)&set(test.premise_group)),
              'missing':{n:f.isna().sum().to_dict() for n,f in [('train',train),('test',test)]},
              'duplicate_pairs':int(train.duplicated(['premise_clean','hypothesis_clean']).sum()),
              'conflicting_pairs':int((train.groupby(['premise_clean','hypothesis_clean']).label.nunique()>1).sum()),
              'class_counts':train.label.value_counts().sort_index().to_dict(),
              'max_class_share_difference':float((tr.label.value_counts(normalize=True)-va.label.value_counts(normalize=True)).abs().max()),
              'max_language_share_difference':float((tr.language.value_counts(normalize=True)-va.language.value_counts(normalize=True)).abs().max()),
              'pos_supported_languages':['en','ru'], 'pos_training_coverage':float(tr.lang_abv.isin(['en','ru']).mean()),
              'preprocessing':'NFKC and whitespace; preserve raw text, case, punctuation, numbers, negation. Missing text becomes empty plus indicator; missing labels/IDs rejected.',
              'split_limitation':'Groups exact normalized premises only, not translations or all near-duplicate semantics. No validation rows removed after inspecting similarity.'}
    # Extend Hamdi's sampled audit to every unique validation premise. This is
    # an audit only: fit on training, never alter the saved validation partition.
    # A capped learned vocabulary can collapse unrelated low-resource-language
    # sentences onto common digits/punctuation. Fixed hashing includes all
    # scripts; only IDF is learned, exclusively from training premises.
    vectorizer = HashingVectorizer(analyzer='char',ngram_range=(3,5),
        n_features=2**19,alternate_sign=False,norm=None,dtype=np.float32)
    unique_tr = tr.drop_duplicates('premise_group')
    unique_va = va.drop_duplicates('premise_group')
    idf=TfidfTransformer()
    xt = idf.fit_transform(vectorizer.transform(unique_tr.premise_clean))
    xv = idf.transform(vectorizer.transform(unique_va.premise_clean))
    rows=[]
    for start in range(0,len(unique_va),128):
        similarities = cosine_similarity(xv[start:start+128],xt)
        nearest = similarities.argmax(axis=1)
        for offset, index in enumerate(nearest):
            vp=unique_va.iloc[start+offset].premise_group
            tp=unique_tr.iloc[index].premise_group
            vg={vp[i:i+3] for i in range(max(len(vp)-2,0))}
            tg={tp[i:i+3] for i in range(max(len(tp)-2,0))}
            rows.append({'validation_id':unique_va.iloc[start+offset].id,'train_id':unique_tr.iloc[index].id,
                         'cosine':float(similarities[offset,index]),
                         'direct_char_trigram_jaccard':len(vg&tg)/max(len(vg|tg),1)})
    audit = pd.DataFrame(rows).sort_values('cosine',ascending=False)
    audit.to_csv(out/'near_duplicate_audit.csv',index=False)
    report['near_duplicate_unique_validation_premises_ge_095'] = int(audit.cosine.ge(.95).sum())
    report['near_duplicate_method']='All unique validation premises; fixed char(3,5) hashing 2**19; IDF fit on unique training premises only; direct trigram Jaccard for interpretation; hashing collisions possible.'
    write_json(out/'data_quality.json',report)
    write_json(out/'preprocessing_summary.json',report)
    return tr,va,report

def candidates():
    # Fixed before viewing validation: include unpruned and regularized anchors.
    params = list(ParameterSampler({
        'criterion':['gini','entropy'], 'max_depth':[5,8,12,20,None],
        'min_samples_split':[2,20,60], 'min_samples_leaf':[1,5,15,30],
        'max_features':[None,'sqrt',.5], 'class_weight':[None,'balanced'],
        'ccp_alpha':[0.,.0002,.001,.003]},n_iter=14,random_state=SEED))
    return [{}, {'max_depth':8,'min_samples_leaf':15,'min_samples_split':20},
            {'max_depth':12,'min_samples_leaf':5,'criterion':'entropy','ccp_alpha':.0002}] + params

def tune(tr,out):
    ensure_pos_resources()
    cv = list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(tr,tr.label,tr.premise_group))
    fold_ids=[]
    for fold,(a,b) in enumerate(cv):
        assert set(tr.iloc[a].premise_group).isdisjoint(tr.iloc[b].premise_group)
        assert set(tr.iloc[a].label)==set(tr.iloc[b].label)=={0,1,2}
        fold_ids.extend({'id':v,'fold':fold} for v in tr.iloc[b].id)
    pd.DataFrame(fold_ids).to_csv(out/'cv_fold_manifest.csv',index=False)
    configs = [('numeric',False),('numeric',True),('word',True),('char',True),
               ('combined',True),('combined',False),('selected',True),('svd',True)]
    specs=[]
    for mode,pos in configs:
        for i,p in enumerate(candidates()):
            specs.append({'name':f'DT_{mode}_{"pos" if pos else "noPOS"}_{i}', 'algorithm':'DecisionTree',
                          'mode':mode,'pos':pos,'params':p})
    # A compact, distinct ensemble comparison on the same features and folds.
    for i,p in enumerate([
        {'n_estimators':120,'max_depth':None,'min_samples_leaf':2,'max_features':'sqrt'},
        {'n_estimators':120,'max_depth':24,'min_samples_leaf':5,'max_features':.2},
        {'n_estimators':120,'max_depth':None,'min_samples_leaf':5,'max_features':.2,'class_weight':'balanced_subsample'},
    ]):
        specs.append({'name':f'RF_selected_pos_{i}','algorithm':'RandomForest','mode':'selected','pos':True,'params':p})
    plan={'specs':specs,'features_sha256':hashlib.sha256(Path(__file__).with_name('features.py').read_text(encoding='utf-8').encode()).hexdigest(),
          'sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'seed':SEED,'folds':3}
    plan_path=out/'search_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text(encoding='utf-8'))==plan, 'Cached CV belongs to a different experiment plan or environment'
    else:
        write_json(plan_path,plan)
    # Resume completed fits after an interrupted run; source and split hashes
    # are checked by the caller when resuming an existing evidence directory.
    measurements=pd.read_csv(out/'cv_fold_results.csv').to_dict('records') if (out/'cv_fold_results.csv').exists() else []
    completed={(m['name'],int(m['fold'])) for m in measurements}
    for mode,pos in configs:
        for fold,(a,b) in enumerate(cv):
            subset=[s for s in specs if s['mode']==mode and s['pos']==pos and (s['name'],fold) not in completed]
            if not subset:
                continue
            started=perf_counter()
            features=PairFeatures(mode=mode,include_pos=pos)
            xa=features.fit_transform(tr.iloc[a],tr.iloc[a].label)
            xb=features.transform(tr.iloc[b]); feature_seconds=perf_counter()-started
            print(f'CV {mode} POS={pos} fold={fold}: {xa.shape}, features {feature_seconds:.1f}s',flush=True)
            for spec in subset:
                model=make_classifier(spec)
                started=perf_counter();model.fit(xa,tr.iloc[a].label);seconds=perf_counter()-started
                pred=model.predict(xb)
                measurements.append({'name':spec['name'],'fold':fold,'accuracy':accuracy_score(tr.iloc[b].label,pred),
                    'macro_f1':f1_score(tr.iloc[b].label,pred,average='macro'),
                    'train_accuracy':model.score(xa,tr.iloc[a].label),'fit_seconds':seconds,'feature_seconds':feature_seconds})
            pd.DataFrame(measurements).to_csv(out/'cv_fold_results.csv',index=False)
    raw=pd.DataFrame(measurements)
    table=raw.groupby('name').agg(cv_accuracy=('accuracy','mean'),cv_accuracy_std=('accuracy','std'),
        cv_macro_f1=('macro_f1','mean'),cv_train_accuracy=('train_accuracy','mean'),
        cv_fit_seconds=('fit_seconds','sum'),cv_feature_seconds=('feature_seconds','sum')).reset_index()
    table=table.merge(pd.DataFrame([{**s,'params':json.dumps(s['params'],sort_keys=True)} for s in specs]),on='name')
    table=table.sort_values(['cv_accuracy','cv_macro_f1','name'],ascending=[False,False,True])
    table.to_csv(out/'cv_results.csv',index=False)
    by_name={s['name']:s for s in specs}
    # Freeze all finalists before reading validation scores. Overall selection
    # requires n-grams + POS per rubric; ablations are diagnostic only.
    # Runtime suitability is part of selection. Preserve slow SVD experiments
    # as comparison evidence but exclude them from the deployable shortlist.
    eligible=table[(table['pos']) & ~table['mode'].isin(['numeric','svd'])]
    chosen=by_name[eligible.iloc[0]['name']]
    selected=[by_name[g.iloc[0]['name']] for _,g in table.groupby(['algorithm','mode','pos'])]
    # Keep a genuine unconstrained TF-IDF+POS baseline to expose overfitting.
    baseline=by_name['DT_combined_pos_0']
    if baseline not in selected:
        selected.insert(0,baseline)
    write_json(out/'selection.json',{'primary_metric':'mean inner grouped-CV accuracy; macro-F1 tie break',
        'chosen':chosen,'finalists':selected,'validation_used_for_selection':False,
        'deployment_exclusions':{'numeric':'No n-gram predictive features','svd':'First-fold feature construction took 826.69 seconds; use direct/selected sparse text for predictable cost'},
        'candidates':len(specs),'folds':3,'seed':SEED})
    return selected,chosen,table

def make_classifier(spec):
    if spec['algorithm']=='DecisionTree':
        return DecisionTreeClassifier(random_state=SEED,**spec['params'])
    return RandomForestClassifier(random_state=SEED,n_jobs=2,**spec['params'])

def evaluate(tr,va,selected,out,include_dummy=True):
    rows=[]
    artifacts=out/'models';artifacts.mkdir(exist_ok=True)
    dummy=[{'name':'Dummy_majority','algorithm':'Dummy','mode':'numeric','pos':False,'params':{}}] if include_dummy else []
    for spec in dummy+selected:
        started=perf_counter()
        model = DummyClassifier(strategy='most_frequent') if spec['algorithm']=='Dummy' else make_classifier(spec)
        features=PairFeatures(mode=spec['mode'],include_pos=spec['pos'])
        pipe=Pipeline([('features',features),('classifier',model)])
        pipe.fit(tr,tr.label);fit_seconds=perf_counter()-started
        started=perf_counter(); pred=pipe.predict(va);predict_seconds=perf_counter()-started
        name=spec['name']
        row={'name':name,'algorithm':spec['algorithm'],'mode':spec['mode'],'pos':spec['pos'],
             'accuracy':accuracy_score(va.label,pred),'macro_f1':f1_score(va.label,pred,average='macro'),
             'train_accuracy':pipe.score(tr,tr.label),'fit_seconds':fit_seconds,'predict_seconds':predict_seconds,
             'feature_count':len(features.names_),'params':json.dumps(spec['params'],sort_keys=True)}
        if hasattr(model,'tree_'):
            row.update(depth=model.get_depth(),leaves=model.get_n_leaves())
        rows.append(row)
        write_json(out/f'{name}_classification_report.json',classification_report(va.label,pred,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0))
        cm=confusion_matrix(va.label,pred,labels=[0,1,2])
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(out/f'{name}_confusion_matrix.csv')
        fig,ax=plt.subplots(figsize=(6,5));ConfusionMatrixDisplay(cm,display_labels=LABELS).plot(ax=ax,colorbar=False)
        ax.set_title(name);fig.tight_layout();fig.savefig(out/f'{name}_confusion_matrix.png',dpi=140);plt.close(fig)
        predictions=va[['id','premise','hypothesis','language','label']].copy()
        predictions['prediction']=pred
        predictions.to_csv(out/f'{name}_validation_predictions.csv',index=False)
        errors=predictions[predictions.label.ne(predictions.prediction)].copy()
        errors.to_csv(out/f'{name}_errors.csv',index=False)
        lang=[]
        for language,g in predictions.groupby('language'):
            acc=accuracy_score(g.label,g.prediction);n=len(g)
            # Wilson interval is descriptive at row level; correlated premise
            # groups mean it is not a formal independent-sample inference.
            z=1.96;denom=1+z*z/n;center=(acc+z*z/(2*n))/denom
            half=z*np.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/denom
            lang.append({'language':language,'count':n,'accuracy':acc,
                'macro_f1':f1_score(g.label,g.prediction,labels=[0,1,2],average='macro',zero_division=0),
                'wilson_low_descriptive':center-half,'wilson_high_descriptive':center+half})
        pd.DataFrame(lang).to_csv(out/f'{name}_language_metrics.csv',index=False)
        if hasattr(model,'feature_importances_'):
            importance=pd.DataFrame({'feature':features.names_,'importance':model.feature_importances_}).sort_values('importance',ascending=False)
            importance.to_csv(out/f'{name}_feature_importance.csv',index=False)
            row['pos_importance']=float(importance.loc[importance.feature.str.startswith('pos_'),'importance'].sum())
            row['text_importance']=float(importance.loc[importance.feature.str.contains('_(?:word|char)__|text_svd',regex=True),'importance'].sum())
        joblib.dump(pipe,artifacts/f'{name}.joblib',compress=3)
        print(f'Validation {name}: accuracy={row["accuracy"]:.4f}, macro-F1={row["macro_f1"]:.4f}',flush=True)
    table=pd.DataFrame(rows).sort_values('accuracy',ascending=False)
    table.to_csv(out/'results.csv',index=False)
    return table

def make_submission(train,test,sample,spec,out):
    ensure_pos_resources()
    started=perf_counter()
    pipe=Pipeline([('features',PairFeatures(mode=spec['mode'],include_pos=spec['pos'])),('classifier',make_classifier(spec))])
    pipe.fit(train,train.label)
    prediction=pipe.predict(test).astype(int)
    submission=sample[['id']].merge(pd.DataFrame({'id':test.id,'prediction':prediction}),on='id',how='left',validate='one_to_one')
    assert list(submission.columns)==['id','prediction'] and len(submission)==5195
    assert submission.id.equals(sample.id) and set(submission.id)==set(test.id)
    assert not submission.prediction.isna().any() and set(submission.prediction)<= {0,1,2}
    submission['prediction']=submission.prediction.astype(int)
    out.mkdir(exist_ok=True,parents=True)
    submission.to_csv(out/'submission.csv',index=False)
    joblib.dump(pipe,out/'final_pipeline.joblib',compress=3)
    write_json(out/'submission_provenance.json',{'model':spec,'full_training_rows':len(train),'test_rows':len(test),
        'seconds':perf_counter()-started,'sha256':sha(out/'submission.csv'),
        'environment':'Kaggle' if Path('/kaggle/working').exists() else 'local',
        'submitted_to_kaggle':False,'score':None,'notebook_version':None})
    return submission

def run(data_dir='data', output_dir='artifacts/block1', root='.'):
    started=perf_counter();root=Path(root);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'cv_fold_results.csv').exists():
        previous=json.loads((out/'data_quality.json').read_text(encoding='utf-8'))
        assert all(sha(Path(data_dir)/n)==digest for n,digest in previous['source_sha256'].items())
        # Git may translate CSV line endings on Windows. Verify the complete
        # ID/order/split table rather than comparing platform-dependent bytes.
        assert pd.read_csv(root/'preprocessing/split_manifest.csv').equals(pd.read_csv(out/'split_manifest.csv'))
    train,test,sample=load_data(data_dir)
    tr,va,quality=audit_and_split(train,test,data_dir,root,out)
    print(f'Fixed split {len(tr)}/{len(va)}; exact premise overlap 0',flush=True)
    # Bound BLAS threads so SVD cannot oversubscribe a laptop CPU.
    with threadpool_limits(limits=2):
        selected,chosen,cv=tune(tr,out)
        results=evaluate(tr,va,selected,out)
        make_submission(train,test,sample,chosen,out)
    write_json(out/'execution.json',{'total_seconds':perf_counter()-started,'python':platform.python_version(),
        'packages':{m.__name__:m.__version__ for m in [np,pd,sklearn,scipy,matplotlib,nltk]},
        'seed':SEED,'chosen_before_validation':chosen,'kaggle_execution_confirmed':False})
    return results

def reproduce_frozen(data_dir='data', output_dir='artifacts/notebook_run', root='.', evidence='block1/results'):
    """Reproduce fits/predictions after the already-executed grouped search.

    Search evidence is copied, not presented as newly recomputed. Set the
    notebook's REPEAT_SEARCH flag to execute the full training-only search.
    """
    import shutil
    started=perf_counter();root=Path(root);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    evidence=Path(evidence)
    prior=json.loads((evidence/'data_quality.json').read_text(encoding='utf-8'))
    for name,digest in prior['source_sha256'].items():
        assert sha(Path(data_dir)/name)==digest, 'Frozen search requires identical official input files'
    assert pd.read_csv(root/'preprocessing/split_manifest.csv').equals(pd.read_csv(evidence/'split_manifest.csv'))
    for path in evidence.iterdir():
        if path.is_file() and path.suffix in {'.csv','.json','.png','.md'}:
            shutil.copyfile(path,out/path.name)
    plan_path=out/'search_plan.json'
    if plan_path.exists():
        plan=json.loads(plan_path.read_text(encoding='utf-8'))
        current_hash=hashlib.sha256(Path(__file__).with_name('features.py').read_text(encoding='utf-8').encode()).hexdigest()
        assert plan['features_sha256']==current_hash, 'Frozen search feature source changed'
        assert plan['sklearn']==sklearn.__version__ and plan['numpy']==np.__version__ and plan['scipy']==scipy.__version__, 'Use the pinned environment for exact replay'
    selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))
    selected=selection['finalists']
    baseline={'name':'DT_combined_pos_0','algorithm':'DecisionTree','mode':'combined','pos':True,'params':{}}
    if not any(s['name']==baseline['name'] for s in selected):
        selected.insert(0,baseline)
    selection['finalists']=selected
    write_json(out/'selection.json',selection)
    train,test,sample=load_data(data_dir)
    tr,va,_=audit_and_split(train,test,data_dir,root,out)
    folds=pd.read_csv(out/'cv_fold_manifest.csv')
    assert set(folds.id)==set(tr.id) and folds.id.is_unique
    allocations=folds.set_index('id').fold
    assert tr.groupby('premise_group').id.apply(lambda ids: allocations.loc[ids].nunique()).max()==1
    ensure_pos_resources()
    cv=pd.read_csv(out/'cv_results.csv')
    best_dt=cv[(cv.algorithm=='DecisionTree') & cv['pos'] & ~cv['mode'].isin(['numeric','svd'])].iloc[0]['name']
    best_rf=cv[cv.algorithm.eq('RandomForest')].iloc[0]['name']
    fresh_specs=[s for s in selected if s['name'] in {best_dt,best_rf}]
    original_results=pd.read_csv(evidence/'results.csv')
    with threadpool_limits(limits=2):
        fresh=evaluate(tr,va,fresh_specs,out,include_dummy=False)
        for name in fresh.name:
            old=pd.read_csv(evidence/f'{name}_validation_predictions.csv')
            new=pd.read_csv(out/f'{name}_validation_predictions.csv')
            assert old[['id','label','prediction']].equals(new[['id','label','prediction']]), 'Prediction reproducibility failure'
        retained=original_results[~original_results.name.isin(fresh.name)].copy()
        retained['refitted_in_notebook']=False
        fresh['refitted_in_notebook']=True
        results=pd.concat([fresh,retained],ignore_index=True).sort_values('accuracy',ascending=False)
        results.to_csv(out/'results.csv',index=False)
        make_submission(train,test,sample,selection['chosen'],out)
    write_json(out/'execution.json',{'total_seconds':perf_counter()-started,'python':platform.python_version(),
        'packages':{m.__name__:m.__version__ for m in [np,pd,sklearn,scipy,matplotlib,nltk]},
        'seed':SEED,'chosen_before_validation':selection['chosen'],'kaggle_execution_confirmed':False,
        'search_recomputed_this_run':False,'freshly_refitted_models':fresh.name.tolist(),
        'predictions_identical_to_original':True,
        'original_search_execution':json.loads((evidence/'execution.json').read_text(encoding='utf-8'))})
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',default='data');parser.add_argument('--output-dir',default='artifacts/block1')
    args=parser.parse_args();run(args.data_dir,args.output_dir)
