"""CPU/offline Kaggle runner. No network access, test labels or copied outputs."""
import argparse,hashlib,json,os,platform,time
from pathlib import Path
import numpy as np,pandas as pd,sklearn,scipy,nltk,joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from threadpoolctl import threadpool_limits
from block1.features import PairFeatures,prepare
from block1.refinement_features import InteractionFeatures

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,data):Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
def pipeline(spec):
    f=PairFeatures(mode='selected',include_pos=True) if spec['representation']=='legacy_selected2500' else InteractionFeatures(k=5000)
    if spec['algorithm']=='RandomForest':model=RandomForestClassifier(random_state=42,n_jobs=2,**spec['params'])
    elif spec['algorithm']=='DecisionTree':model=DecisionTreeClassifier(random_state=42,**spec['params'])
    else:model=Pipeline([('scale',MaxAbsScaler()),('svc',LinearSVC(random_state=42,max_iter=15000,**spec['params']))])
    return Pipeline([('features',f),('classifier',model)])

def run(data_dir,output_dir,selection_path):
    started=time.perf_counter();data_dir=Path(data_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    configuration=json.loads(Path(selection_path).read_text(encoding='utf-8'));spec=configuration['spec']
    for name,digest in configuration['source_sha256'].items():
        assert sha(data_dir/name)==digest, 'Official input file differs from reviewed source: '+name
    train=pd.read_csv(data_dir/'train.csv');test=pd.read_csv(data_dir/'test.csv');sample=pd.read_csv(data_dir/'sample_submission.csv')
    assert train.shape==(12120,6) and test.shape==(5195,5) and sample.shape==(5195,2)
    assert list(test.columns)==['id','premise','hypothesis','lang_abv','language'] and list(sample.columns)==['id','prediction']
    assert set(train.label)=={0,1,2} and all(f.id.is_unique for f in [train,test,sample])
    assert set(train.id).isdisjoint(test.id) and set(sample.id)==set(test.id)
    train,test=prepare(train),prepare(test)
    for lang in ['eng','rus']:
        nltk.data.find('taggers/averaged_perceptron_tagger_'+lang)
    i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(train,groups=train.premise_group))
    tr,va=train.iloc[i].reset_index(drop=True),train.iloc[j].reset_index(drop=True)
    assert (len(tr),len(va))==(9667,2453) and set(tr.premise_group).isdisjoint(va.premise_group)
    for frame,key in [(tr,'split_train_id_sha256'),(va,'split_validation_id_sha256')]:
        assert hashlib.sha256('\n'.join(sorted(frame.id)).encode()).hexdigest()==configuration[key]
    with threadpool_limits(limits=2):
        model=pipeline(spec);t=time.perf_counter();model.fit(tr,tr.label);fit_seconds=time.perf_counter()-t
        prediction=model.predict(va)
        predictions=pd.DataFrame({'id':va.id,'prediction':prediction})
        digest=hashlib.sha256(predictions.to_csv(index=False,lineterminator='\n').encode()).hexdigest()
        assert digest==configuration['validation_prediction_sha256'], 'Platform validation predictions differ; inspect before competition submission'
        names=model.named_steps['features'].names_;clf=model.named_steps['classifier']
        weight=clf.feature_importances_ if hasattr(clf,'feature_importances_') else np.abs(clf.named_steps['svc'].coef_).mean(axis=0)
        pos=float(sum(v for n,v in zip(names,weight) if n.startswith('pos_')))
        text=float(sum(v for n,v in zip(names,weight) if '_word__' in n or '_char__' in n))
        assert pos>0 and text>0
        metrics={'accuracy':accuracy_score(va.label,prediction),'macro_f1':f1_score(va.label,prediction,average='macro'),
                 'fit_seconds':fit_seconds,'predictions_identical_to_local':True,'pos_weight':pos,'text_weight':text,
                 'classification_report':classification_report(va.label,prediction,labels=[0,1,2],target_names=['entailment','neutral','contradiction'],output_dict=True,zero_division=0),
                 'confusion_matrix':confusion_matrix(va.label,prediction,labels=[0,1,2]).tolist()}
        save(out/'platform_validation.json',metrics)
        print('PLATFORM VALIDATION',json.dumps(metrics,ensure_ascii=False),flush=True)
        t=time.perf_counter();model=pipeline(spec);model.fit(train,train.label);prediction=model.predict(test).astype(int)
        submission=sample[['id']].merge(pd.DataFrame({'id':test.id,'prediction':prediction}),on='id',how='left',validate='one_to_one')
        assert submission.shape==(5195,2) and submission.id.equals(sample.id) and submission.prediction.notna().all() and set(submission.prediction)<={0,1,2}
        submission.to_csv(out/'submission.csv',index=False,lineterminator='\n')
        assert sha(out/'submission.csv')==configuration['local_submission_sha256'], 'Full refit output differs from local reviewed output'
        # Save only the final fitted pipeline; no credentials or copied predictions are inputs.
        joblib.dump(model,out/'final_pipeline.joblib',compress=3)
        provenance={'spec':spec,'full_training_rows':12120,'test_rows':5195,'full_fit_predict_seconds':time.perf_counter()-t,
            'total_seconds':time.perf_counter()-started,'submission_sha256':sha(out/'submission.csv'),
            'local_refit_identical':True,'python':platform.python_version(),
            'packages':{m.__name__:m.__version__ for m in [np,pd,sklearn,scipy,nltk,joblib]},
            'environment':'Kaggle' if Path('/kaggle/working').exists() else 'local',
            'submitted_to_competition':False,'public_score':None}
        save(out/'platform_provenance.json',provenance)
        assert provenance['total_seconds']<7200
        print('FULL REFIT VERIFIED',json.dumps(provenance),flush=True)
    return provenance

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--selection',required=True)
    a=p.parse_args();run(a.data_dir,a.output_dir,a.selection)
