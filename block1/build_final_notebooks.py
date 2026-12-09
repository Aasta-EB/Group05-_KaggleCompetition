"""Build the final audit notebook and offline Kaggle refit notebook."""
import hashlib,json,subprocess
from pathlib import Path
import nbformat as nbf

def confirmed_kaggle_note(root):
    """Keep later submission evidence separate from earlier cell outputs."""
    path = root / 'block1/refinement_results/kaggle_evidence.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding='utf-8'))
    return (
        '## Confirmed Kaggle submission — 4 December 2026\n\n'
        f"[Platform version {result['notebook_version']}]({result['notebook_url']}) "
        f"completed in {result['notebook_runtime_seconds']} seconds and its "
        '`submission.csv` was submitted successfully. Public accuracy: '
        f"**{result['public_score']:.5f} (54.687%)**; team rank **54** when checked. "
        'Validation and full-refit predictions matched the locally reviewed model. '
        'This score was recorded after model selection, not used to retune it.\n\n'
        'The cell outputs in this repository copy are local execution evidence. '
        'The linked Kaggle version contains the actual platform execution. '
        'The runner writes provenance before competition submission, so its '
        '`submitted_to_competition=false` flag describes that earlier stage. '
        'The later confirmed submission is documented in '
        '`block1/refinement_results/kaggle_evidence.json` and its screenshot.'
    )


def build(write_review=True):
    root=Path.cwd();evidence=root/'block1/refinement_results'
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
    deployment=json.loads((evidence/'deployment_selection.json').read_text(encoding='utf-8'))
    team=json.loads((root/'block1/team_metadata.json').read_text(encoding='utf-8'))
    members='; '.join(f"{m['name']} (`{m['kaggle']}`)" for m in team['members'])
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    fold_content_hash=hashlib.sha256(Path('block1/results/cv_fold_manifest.csv').read_text(encoding='utf-8').encode()).hexdigest()
    setup=nbf.read(root/'block1/02_DecisionTree_Block1.ipynb',as_version=4).cells[2].source
    import re
    setup=re.sub(r'REVISION = [^\n]+',f'REVISION = {revision!r}',setup)
    local=nbf.v4.new_notebook(metadata=metadata)
    local.cells=[
        md('# Block 1 — final audit before Kaggle, 3 December 2026\n\nTeam **Group05!**. '+members+'\n\nThis notebook continues the preserved original EDA and shared preprocessing. The complete original 417-fit study remains in `02_DecisionTree_Block1.ipynb`; this final review adds 90 training-only fits. All reported scores are executed results.\n\n**Scope:** two primary lecture algorithms (Decision Tree and Random Forest), plus an optional explained Linear SVM comparison. The old validation scores were already viewed on 1 December, so this is not a new blind holdout. The extra search was specified before its new fits, used only the training partition, and froze finalists before this round of validation. No Kaggle score selected these settings.'),
        md('## Setup\n\nUse a fresh Colab runtime or the pinned local requirements. Supply the official competition ZIP/CSV files. The reviewed source revision below includes the frozen experiment records. No credentials or external test labels are required.'),
        code(setup),
        md('## Rubric and data integrity\n\nThe original executed EDA covers missing values, duplicates, repeated premises, lengths, class/language frequencies, overlap, negation and numbers. Normalization preserves raw text and logical cues. We keep the original 9,667/2,453 saved split and all three training fold IDs. Hashes below verify official sources and the fixed split. Learned transformations are fitted only within training. The all-script similarity audit is diagnostic, not proof of complete semantic decontamination.'),
        code("import json, hashlib, pandas as pd\nfrom IPython.display import display, Markdown, Image\nfrom block1.experiment import sha\nEVIDENCE=Path('block1/refinement_results')\nplan=json.loads((EVIDENCE/'plan.json').read_text())\nassert all(sha(DATA_DIR/name)==digest for name,digest in plan['source_sha256'].items())\nassert hashlib.sha256(Path('block1/results/cv_fold_manifest.csv').read_text(encoding='utf-8').encode()).hexdigest()=="+repr(fold_content_hash)+"\nprint('Official source hashes and original fold IDs verified (LF/CRLF portable).')\ndisplay(pd.read_csv('block1/results/split_language_counts.csv'))\nprint(Path('block1/FINAL_REVIEW.md').read_text(encoding='utf-8'))"),
        md('## Training-only model selection and actual comparison\n\nBoth representations preserve premise/hypothesis roles. The extension tests shared-vocabulary word differences/products, character n-grams, lexical cosine and new-word mass, and a larger selected-feature budget. These changes are compared as a complete representation configuration, not a causal ablation of each change. POS blocks remain outside selection and are included in every model.\n\nRandom Forest varies tree count, leaf size, feature sampling, depth, criterion and class weights. Decision Tree retains the earlier best settings and adds bounded alternatives. Linear SVM uses one-vs-rest regularized squared-hinge loss and training-only MaxAbs scaling; C controls regularization. SVM is supplementary and does not replace the two required lecture methods. See all 30 candidates and 90 fold fits below.'),
        code("cv=pd.read_csv(EVIDENCE/'cv_results.csv')\nfolds=pd.read_csv(EVIDENCE/'fold_results.csv')\nassert len(cv)==30 and len(folds)==90 and folds.groupby('name').fold.nunique().eq(3).all()\ndisplay(cv)\nselection=json.loads((EVIDENCE/'selection.json').read_text())\nassert selection['validation_used_for_selection'] is False\nprint('Selection frozen before validation:',selection['chosen'])\ndisplay(pd.read_csv(EVIDENCE/'validation_results.csv'))"),
        md('## Per-class metrics, language counts, explanations and feature use\n\nPOS covers English/Russian; other languages have zero grammatical distributions and an explicit coverage flag. This limitation is retained and disclosed rather than silently tagging them with an unrelated model. TF-IDF and POS both have nonzero influence in the fitted finalists. Impurity importances can favor continuous/high-cardinality features and are not causal explanations. English dominates; non-English subsets are small. Do not rank language quality confidently from these counts.'),
        code("for spec in selection['finalists']:\n    name=spec['name']\n    print(name)\n    display(pd.DataFrame(json.loads((EVIDENCE/f'{name}_classification_report.json').read_text())).T)\n    display(Image(filename=str(EVIDENCE/f'{name}_confusion_matrix.png')))\n    display(pd.read_csv(EVIDENCE/f'{name}_language_metrics.csv'))\n    display(pd.read_csv(EVIDENCE/f'{name}_feature_importance.csv').head(20))\n    errors=pd.read_csv(EVIDENCE/f'{name}_errors.csv')\n    with pd.option_context('display.max_colwidth',None):\n        display(errors[errors.language.eq('English')].groupby(['label','prediction']).head(1))"),
        md('## Fresh reproduction of the selected submission model\n\nThe cell below freshly retrains the chosen model on the fixed training partition, asserts identical validation predictions, then refits on all 12,120 labels and asserts identical test predictions. It does not rerun the already executed search. To repeat that search, run `python -m block1.refine` from the repository root with the official CSVs in `data/`. The command resumes only matching cached candidate/fold results; use a new output directory for a fresh full search.\n\nA local CSV does not satisfy the competition-generation requirement. The separate offline Kaggle notebook performs these same checks and full-data refit on the platform.'),
        code("from block1.deployment_runner import run\nOUTPUT=Path('artifacts/final_review_replay')\nprovenance=run(DATA_DIR,OUTPUT,EVIDENCE/'deployment_selection.json')\nprint(json.dumps(provenance,indent=2))\nsubmission=pd.read_csv(OUTPUT/'submission.csv')\nassert submission.shape==(5195,2) and submission.id.is_unique\ndisplay(submission.head())"),
        md('## Interpretation and Block 2 handoff\n\nThe selected 240-tree Forest improves this fixed validation score only modestly over 120 trees; it is not evidence of globally best accuracy or statistical significance. The unrestricted Tree’s 100% training accuracy and 44.64% validation accuracy show overfitting. The selected shallow Tree reaches 53.12%; it is retained as Hamdi’s main classifier work. Sparse features cannot reliably represent paraphrase, scope, temporal details or world knowledge. See `block1/results/RESULTS.md` for concrete explanatory error examples and the prior matched POS ablation.\n\nFor Block 2, reuse the **same split IDs**, features and classifier settings. Fit BERTopic and transformations on the 9,667 training examples only. Refit a training-only baseline or use its saved training-partition model. **Do not evaluate a full-data Kaggle model on validation:** it has already seen those labels. Compare with/without topics on identical examples; improvement is not mandatory.\n\nSimple defense: A Tree splits examples by feature thresholds; pruning and leaf/depth limits control complexity. A Forest averages bootstrapped trees with random feature subsets. TF-IDF captures lexical patterns; POS adds coarse grammar. Grouped CV chooses parameters without repeated validation search. Accuracy measures overall correctness, while macro-F1 weighs every class equally. The final public Kaggle score and version evidence are recorded separately after submission.')]
    confirmed = confirmed_kaggle_note(root)
    if confirmed:
        local.cells.append(md(confirmed))
    if write_review:
        nbf.write(local,root/'block1/04_Final_Block1_Review.ipynb')

    resource_hash=hashlib.sha256(json.dumps(json.loads((root/'artifacts/kaggle_offline/RESOURCE_MANIFEST.json').read_text()),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    kaggle=nbf.v4.new_notebook(metadata=metadata)
    bootstrap=f'''from pathlib import Path
import os,sys,json,hashlib,subprocess,zipfile,shutil,time,csv
STARTED=time.perf_counter()
OUTPUT=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('artifacts/kaggle_offline_local')
OUTPUT.mkdir(parents=True,exist_ok=True)
SOURCE_ROOT=(OUTPUT/'_source').resolve().as_posix()
(Path(SOURCE_ROOT)/'block1').mkdir(parents=True,exist_ok=True)
(Path(SOURCE_ROOT)/'block1/__init__.py').write_text('',encoding='utf-8')
EXPECTED_RESOURCE_MANIFEST={resource_hash!r}
def manifest_sha(path):
    return hashlib.sha256(json.dumps(json.loads(path.read_text(encoding='utf-8')),sort_keys=True,separators=(',',':')).encode()).hexdigest()
if Path('/kaggle/input').exists():
    roots=list(Path('/kaggle/input').rglob('RESOURCE_MANIFEST.json'))
    if not roots:
        archive=next(Path('/kaggle/input').rglob('uclm_block1_offline_runtime.zip'),None)
        if archive is None: raise FileNotFoundError('Attach UCLM Block1 Offline Runtime resources.')
        resource=OUTPUT/'_offline_resources'
        resource.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            assert all((resource/name).resolve().is_relative_to(resource.resolve()) for name in z.namelist())
            z.extractall(resource)
    else: resource=next(p.parent for p in roots if manifest_sha(p)==EXPECTED_RESOURCE_MANIFEST)
else:
    resource=Path('artifacts/kaggle_offline').resolve()
assert manifest_sha(resource/'RESOURCE_MANIFEST.json')==EXPECTED_RESOURCE_MANIFEST
manifest=json.loads((resource/'RESOURCE_MANIFEST.json').read_text())
for name,digest in manifest['files'].items():
    assert hashlib.sha256((resource/name).read_bytes()).hexdigest()==digest, 'Resource checksum mismatch: '+name
PRIVATE_NLTK=OUTPUT/'_private_nltk'
assert PRIVATE_NLTK.resolve().is_relative_to(OUTPUT.resolve())
PRIVATE_NLTK.mkdir(exist_ok=True,mode=0o700)
# New NLTK rejects resources owned/writable by another account. Kaggle inputs
# are mounted with another owner; copy only checksum-verified model JSONs into
# our own private directory rather than disabling the trust protection.
for name,digest in manifest['files'].items():
    if name.startswith('nltk_data/'):
        target=PRIVATE_NLTK/name[len('nltk_data/'):]
        target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        target.write_bytes((resource/name).read_bytes())
        target.chmod(0o600)
        assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
for directory in [PRIVATE_NLTK,*[p for p in PRIVATE_NLTK.rglob('*') if p.is_dir()]]:
    directory.chmod(0o700)
if os.name=='posix':
    assert all(p.stat().st_uid==os.getuid() and p.stat().st_mode & 0o022==0 for p in [PRIVATE_NLTK,*PRIVATE_NLTK.rglob('*')])
PINS=['numpy==2.4.4','pandas==3.0.2','scipy==1.17.1','scikit-learn==1.8.0','nltk==3.10.4','joblib==1.5.3','threadpoolctl==3.6.0']
DEPS=OUTPUT/'_pinned_packages'
if Path('/kaggle/working').exists():
    assert sys.version_info[:2]==(3,13), 'Resource wheels target the verified Kaggle Python 3.13 environment.'
    subprocess.run([sys.executable,'-m','pip','install','--quiet','--disable-pip-version-check','--no-index','--no-compile','--ignore-installed','--target',str(DEPS),'--find-links',str(resource/'wheels'),*PINS],check=True)
print('Offline resources verified. Training runs in a fresh child process to avoid preloaded Kaggle NumPy.')'''
    kaggle.cells=[md('# Group05! — audited Block 1 Kaggle submission\n\n'+members+'\n\n**No Internet or accelerator required.** Attach the official competition and the private `UCLM Block1 Offline Runtime` dataset. These resources contain official PyPI packages and frozen English/Russian POS weights, not NLI labels or predictions. The model was frozen by training-only grouped CV before validation and before Kaggle scoring.\n\nThis notebook checks official input hashes, verifies the original validation IDs and predictions, refits on all labeled training data, and generates `submission.csv` on Kaggle. The two-hour published competition limit is enforced in code. The required Tree/Forest experiments, EDA and discussion are retained in the executed review notebook and GitHub repository.'),
        md('## Offline, isolated and pinned setup\n\nKaggle’s verified Python 3.13 runtime preloads a different NumPy version. Installing over a live import is unsafe; dependencies are therefore installed into a separate directory and used only by a fresh child process. The parent notebook uses only the Python standard library.'),code(bootstrap)]
    sources={name:(root/'block1'/name).read_text(encoding='utf-8') for name in ['features.py','refinement_features.py','deployment_runner.py']}
    for name,source in sources.items():
        kaggle.cells += [md('## Reviewed source: '+name),code(f'%%writefile "{{SOURCE_ROOT}}/block1/{name}"\n'+source)]
    hashes={name:hashlib.sha256(source.encode()).hexdigest() for name,source in sources.items()}
    final=f'''SELECTION={deployment!r}
SOURCE_HASHES={hashes!r}
for name,digest in SOURCE_HASHES.items():
    assert hashlib.sha256((Path(SOURCE_ROOT)/'block1'/name).read_text(encoding='utf-8').encode()).hexdigest()==digest
selection_path=OUTPUT/'deployment_selection.json'
selection_path.write_text(json.dumps(SELECTION,indent=2),encoding='utf-8')
if os.environ.get('NLI_DATA_DIR'): data_dir=Path(os.environ['NLI_DATA_DIR'])
else: data_dir=next(p.parent for p in Path('/kaggle/input').rglob('train.csv') if all((p.parent/n).exists() for n in ['train.csv','test.csv','sample_submission.csv']))
child_env=os.environ.copy()
child_env['PYTHONPATH']=os.pathsep.join([str(DEPS),SOURCE_ROOT]) if Path('/kaggle/working').exists() else SOURCE_ROOT
child_env['NLTK_DATA']=str(PRIVATE_NLTK.resolve())
if Path('/kaggle/working').exists(): child_env['PYTHONNOUSERSITE']='1'
else: child_env.pop('PYTHONNOUSERSITE',None)
subprocess.run([sys.executable,'-m','block1.deployment_runner','--data-dir',str(data_dir.resolve()),'--output-dir',str(OUTPUT.resolve()),'--selection',str(selection_path.resolve())],env=child_env,cwd=SOURCE_ROOT,check=True)
with (OUTPUT/'submission.csv').open(encoding='utf-8',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['id','prediction'];rows=list(reader)
with (data_dir/'sample_submission.csv').open(encoding='utf-8',newline='') as f: expected=list(csv.DictReader(f))
assert len(rows)==5195 and [r['id'] for r in rows]==[r['id'] for r in expected]
assert len({{r['id'] for r in rows}})==5195 and all(r['prediction'] in {{'0','1','2'}} for r in rows)
assert time.perf_counter()-STARTED<7200
print('Verified all 5195 IDs and predictions. Output:',OUTPUT/'submission.csv')
print((OUTPUT/'platform_provenance.json').read_text())
if DEPS.exists():
    assert DEPS.resolve().is_relative_to(OUTPUT.resolve())
    shutil.rmtree(DEPS)
extracted=OUTPUT/'_offline_resources'
if extracted.exists():
    assert extracted.resolve().is_relative_to(OUTPUT.resolve())
    shutil.rmtree(extracted)
'''
    kaggle.cells += [md('## Fresh validation and full-data refit\n\nNo fitting uses official test labels. If validation or full-refit predictions differ from the locally reviewed model, execution stops before submission. A score is not claimed until Kaggle confirms the competition submission.'),code(final),md('## Evidence\n\nAfter Save & Run All succeeds, submit this version’s `submission.csv` from the notebook Output section. Retain the notebook version, public score, date and leaderboard position. This run is an audited candidate; it does not overwrite teammates’ notebooks or declare the group’s final assessment submission.\n\n[GitHub / Hamdi-Branch](https://github.com/Aasta-EB/Group05-_KaggleCompetition/tree/Hamdi-Branch) · [Competition](https://www.kaggle.com/competitions/contradictory-my-dear-watson)')]
    if confirmed:
        kaggle.cells.append(md(confirmed))
    nbf.write(kaggle,root/'block1/05_Kaggle_Offline_Submission.ipynb')

if __name__=='__main__':build()
