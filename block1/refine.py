"""3 December preregistered training-only extension; frozen legacy split."""
import json,hashlib,platform
from pathlib import Path
from time import perf_counter
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.metrics import accuracy_score,f1_score
from threadpoolctl import threadpool_limits
from block1.features import PairFeatures,ensure_pos_resources
from block1.refinement_features import InteractionFeatures
from block1.experiment import load_data,write_json,sha

def features(name):
    return PairFeatures(mode='selected',include_pos=True) if name=='legacy_selected2500' else InteractionFeatures(k=5000)

def classifier(spec):
    if spec['algorithm']=='DecisionTree':return DecisionTreeClassifier(random_state=42,**spec['params'])
    if spec['algorithm']=='RandomForest':return RandomForestClassifier(random_state=42,n_jobs=2,**spec['params'])
    return Pipeline([('scale',MaxAbsScaler()),('svc',LinearSVC(random_state=42,max_iter=15000,**spec['params']))])

def plan():
    """List the complete search before fitting; do not extend it after scoring."""
    forest=[
        dict(n_estimators=120,min_samples_leaf=2,max_features='sqrt'),
        dict(n_estimators=240,min_samples_leaf=2,max_features='sqrt'),
        dict(n_estimators=240,min_samples_leaf=5,max_features='sqrt'),
        dict(n_estimators=240,min_samples_leaf=10,max_features='sqrt'),
        dict(n_estimators=240,min_samples_leaf=2,max_features=.05),
        dict(n_estimators=240,min_samples_leaf=5,max_features=.05),
        dict(n_estimators=240,min_samples_leaf=5,max_features=.15,max_depth=24),
        dict(n_estimators=240,min_samples_leaf=10,max_features=.15,criterion='entropy',class_weight='balanced_subsample')]
    trees=[
        dict(criterion='entropy',max_depth=5,min_samples_leaf=30,min_samples_split=20,max_features=.5,class_weight='balanced',ccp_alpha=.0002),
        dict(criterion='entropy',max_depth=8,min_samples_leaf=30,min_samples_split=20,max_features=.5,class_weight='balanced',ccp_alpha=.0005),
        dict(criterion='entropy',max_depth=12,min_samples_leaf=10,min_samples_split=20,ccp_alpha=.001),
        dict(criterion='gini',max_depth=5,min_samples_leaf=20,ccp_alpha=.0002)]
    specs=[]
    for representation in ['legacy_selected2500','interaction_selected5000']:
        for algorithm,params in [('RandomForest',forest),('DecisionTree',trees),('LinearSVM',[{'C':.25},{'C':1.},{'C':4.}])]:
            for i,p in enumerate(params):
                specs.append(dict(name=f'{algorithm}_{representation}_{i}',algorithm=algorithm,representation=representation,params=p))
    return dict(date='2026-12-03',seed=42,source_sha256=json.loads(Path('block1/results/data_quality.json').read_text())['source_sha256'],
        fold_manifest_sha256=sha('block1/results/cv_fold_manifest.csv'),specs=specs,
        selection='Highest mean training-only grouped-CV accuracy, macro-F1 tie break. No validation or Kaggle test score in search.',
        limitation='The fixed validation was already viewed in the 1 December study; it is not a new blind holdout. This extension is declared before its new fits and evaluates only frozen finalists once.',
        representation_note='Two complete representations are compared: coordinate interactions and selector budget change together. This does not isolate a causal effect of either change.',
        svm_explanation='Linear SVM learns separating hyperplanes by regularized squared-hinge loss (one-vs-rest). C controls regularization; training-only MaxAbs scaling balances numeric and TF-IDF blocks. Not a primary lecture-list algorithm, so Tree and Forest remain the required comparison.')

def search(out=Path('artifacts/refinement')):
    """Choose settings using only the training partition's three saved folds."""
    out.mkdir(parents=True,exist_ok=True);p=plan()
    if (out/'plan.json').exists():
        previous=json.loads((out/'plan.json').read_text())
        # This historical checksum describes bytes on the original platform;
        # LF/CRLF translation does not change the split. Check all other plan
        # fields exactly and independently reproduce every fold below.
        assert {k:v for k,v in previous.items() if k!='fold_manifest_sha256'}=={k:v for k,v in p.items() if k!='fold_manifest_sha256'}
    else:write_json(out/'plan.json',p)
    train,test,sample=load_data('data')
    assert all(sha(Path('data')/n)==v for n,v in p['source_sha256'].items())
    manifest=pd.read_csv('preprocessing/split_manifest.csv').set_index('id').split
    # Validation rows are deliberately left out of the search, including IDF
    # learning and feature selection. Their labels cannot influence a candidate.
    tr=train[train.id.map(manifest).eq('train')].reset_index(drop=True)
    folds=pd.read_csv('block1/results/cv_fold_manifest.csv').set_index('id').fold
    assert set(folds.index)==set(tr.id) and tr.groupby('premise_group').id.apply(lambda s:folds.loc[s].nunique()).max()==1
    from sklearn.model_selection import StratifiedGroupKFold
    for fold,(_,indices) in enumerate(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(tr,tr.label,tr.premise_group)):
        assert set(tr.iloc[indices].id)==set(folds[folds.eq(fold)].index)
    rows=pd.read_csv(out/'fold_results.csv').to_dict('records') if (out/'fold_results.csv').exists() else []
    completed={(r['name'],r['fold']) for r in rows}
    ensure_pos_resources();started=perf_counter()
    with threadpool_limits(limits=2):
        for representation in ['legacy_selected2500','interaction_selected5000']:
            for fold in [0,1,2]:
                candidates=[s for s in p['specs'] if s['representation']==representation and (s['name'],fold) not in completed]
                if not candidates:continue
                b=tr.id.map(folds).eq(fold).to_numpy();a=~b
                assert set(tr.loc[a].premise_group).isdisjoint(tr.loc[b].premise_group)
                # Candidates in this fold share one representation fitted on
                # the fold's training rows. The held-out fold is transform-only.
                t=perf_counter();f=features(representation)
                xa=f.fit_transform(tr.loc[a],tr.loc[a].label);xb=f.transform(tr.loc[b]);elapsed=perf_counter()-t
                assert xa.shape[1]==len(f.names_) and np.isfinite(xa.data).all()
                print(representation,'fold',fold,xa.shape,'features_seconds',round(elapsed,2),flush=True)
                for spec in candidates:
                    model=classifier(spec);t=perf_counter();model.fit(xa,tr.loc[a].label);fit_seconds=perf_counter()-t
                    prediction=model.predict(xb)
                    rows.append(dict(name=spec['name'],fold=fold,accuracy=accuracy_score(tr.loc[b].label,prediction),macro_f1=f1_score(tr.loc[b].label,prediction,average='macro'),train_accuracy=model.score(xa,tr.loc[a].label),fit_seconds=fit_seconds,feature_seconds=elapsed))
                    pd.DataFrame(rows).to_csv(out/'fold_results.csv',index=False)
                    print(spec['name'],fold,round(rows[-1]['accuracy'],4),flush=True)
    table=pd.DataFrame(rows).groupby('name').agg(cv_accuracy=('accuracy','mean'),cv_accuracy_std=('accuracy','std'),cv_macro_f1=('macro_f1','mean'),train_accuracy=('train_accuracy','mean'),fit_seconds=('fit_seconds','sum'),feature_seconds=('feature_seconds','sum')).reset_index()
    table=table.merge(pd.DataFrame([{**s,'params':json.dumps(s['params'],sort_keys=True)} for s in p['specs']]),on='name').sort_values(['cv_accuracy','cv_macro_f1','name'],ascending=[False,False,True])
    assert len(rows)==90 and len(table)==30
    table.to_csv(out/'cv_results.csv',index=False)
    # Freeze the overall winner and each algorithm's best configuration before
    # evaluating the saved validation partition. Kaggle scores play no role.
    lookup={s['name']:s for s in p['specs']}
    selection=dict(chosen=lookup[table.iloc[0]['name']],finalists=[lookup[g.iloc[0]['name']] for _,g in table.groupby('algorithm')],validation_used_for_selection=False,kaggle_score_used_for_selection=False,cv_seconds=perf_counter()-started)
    write_json(out/'selection.json',selection)
    print('FROZEN SELECTION',selection,flush=True)
    return selection

def evaluate_finalists(out=Path('artifacts/refinement')):
    """Report the already selected finalists; this function does not retune them."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
    selection=json.loads((out/'selection.json').read_text())
    train,test,sample=load_data('data')
    manifest=pd.read_csv('preprocessing/split_manifest.csv').set_index('id').split
    tr=train[train.id.map(manifest).eq('train')].reset_index(drop=True)
    va=train[train.id.map(manifest).eq('validation')].reset_index(drop=True)
    labels=['entailment','neutral','contradiction'];results=[]
    with threadpool_limits(limits=2):
        for spec in selection['finalists']:
            name=spec['name'];pipe=Pipeline([('features',features(spec['representation'])),('classifier',classifier(spec))])
            t=perf_counter();pipe.fit(tr,tr.label);fit_seconds=perf_counter()-t
            t=perf_counter();prediction=pipe.predict(va);predict_seconds=perf_counter()-t
            report=classification_report(va.label,prediction,labels=[0,1,2],target_names=labels,zero_division=0,output_dict=True)
            cm=confusion_matrix(va.label,prediction,labels=[0,1,2])
            write_json(out/f'{name}_classification_report.json',report)
            pd.DataFrame(cm,index=labels,columns=labels).to_csv(out/f'{name}_confusion_matrix.csv')
            fig,ax=plt.subplots(figsize=(6,5));ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,colorbar=False);ax.set_title(name);fig.tight_layout();fig.savefig(out/f'{name}_confusion_matrix.png',dpi=140);plt.close(fig)
            predictions=va[['id','premise','hypothesis','language','label']].copy();predictions['prediction']=prediction
            predictions.to_csv(out/f'{name}_predictions.csv',index=False)
            predictions[predictions.label.ne(predictions.prediction)].to_csv(out/f'{name}_errors.csv',index=False)
            language=[]
            for lang,g in predictions.groupby('language'):
                language.append(dict(language=lang,count=len(g),accuracy=accuracy_score(g.label,g.prediction),macro_f1=f1_score(g.label,g.prediction,labels=[0,1,2],average='macro',zero_division=0)))
            pd.DataFrame(language).to_csv(out/f'{name}_language_metrics.csv',index=False)
            model=pipe.named_steps['classifier'];names=pipe.named_steps['features'].names_
            importance=model.feature_importances_ if hasattr(model,'feature_importances_') else np.abs(model.named_steps['svc'].coef_).mean(axis=0)
            weights=pd.DataFrame({'feature':names,'importance':importance}).sort_values('importance',ascending=False)
            weights.to_csv(out/f'{name}_feature_importance.csv',index=False)
            pos_weight=float(weights.loc[weights.feature.str.startswith('pos_'),'importance'].sum())
            text_weight=float(weights.loc[weights.feature.str.contains('_(?:word|char)__'),'importance'].sum())
            assert pos_weight>0 and text_weight>0, 'Required NLP blocks must affect prediction'
            results.append(dict(name=name,algorithm=spec['algorithm'],representation=spec['representation'],accuracy=accuracy_score(va.label,prediction),macro_f1=f1_score(va.label,prediction,average='macro'),train_accuracy=pipe.score(tr,tr.label),fit_seconds=fit_seconds,predict_seconds=predict_seconds,features=len(names),pos_weight=pos_weight,text_weight=text_weight,params=json.dumps(spec['params'],sort_keys=True)))
            joblib.dump(pipe,out/f'{name}.joblib',compress=3)
            print('VALIDATION',results[-1],flush=True)
        chosen=selection['chosen']
        pipe=Pipeline([('features',features(chosen['representation'])),('classifier',classifier(chosen))])
        t=perf_counter();pipe.fit(train,train.label);prediction=pipe.predict(test).astype(int)
        submission=sample[['id']].merge(pd.DataFrame({'id':test.id,'prediction':prediction}),on='id',how='left',validate='one_to_one')
        assert len(submission)==5195 and submission.id.equals(sample.id) and not submission.prediction.isna().any() and set(submission.prediction)<={0,1,2}
        submission.to_csv(out/'submission.csv',index=False,lineterminator='\n');joblib.dump(pipe,out/'final_pipeline.joblib',compress=3)
        write_json(out/'full_fit.json',dict(spec=chosen,seconds=perf_counter()-t,rows=12120,test_rows=5195,submission_sha256=sha(out/'submission.csv'),environment='local'))
    table=pd.DataFrame(results);table.to_csv(out/'validation_results.csv',index=False)
    chosen_predictions=pd.read_csv(out/f'{chosen["name"]}_predictions.csv')
    canonical=chosen_predictions[['id','prediction']].to_csv(index=False,lineterminator='\n').encode()
    write_json(out/'deployment_selection.json',dict(spec=chosen,source_sha256=plan()['source_sha256'],validation_prediction_sha256=hashlib.sha256(canonical).hexdigest(),local_validation_accuracy=float(table.set_index('name').loc[chosen['name'],'accuracy']),local_validation_macro_f1=float(table.set_index('name').loc[chosen['name'],'macro_f1']),local_submission_sha256=sha(out/'submission.csv'),split_train_id_sha256=hashlib.sha256('\n'.join(sorted(tr.id)).encode()).hexdigest(),split_validation_id_sha256=hashlib.sha256('\n'.join(sorted(va.id)).encode()).hexdigest()))
    return table

if __name__=='__main__':
    search()
    evaluate_finalists()
