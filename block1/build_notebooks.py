"""Build the review notebook and self-contained Kaggle notebook from source."""
import ast
import json
from pathlib import Path
import subprocess
import nbformat as nbf

def build(output='artifacts/block1'):
    out=Path(output)
    selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    nb=nbf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nb.cells=[
        md('# UCLM Block 1 — Decision Tree and Random Forest\n\nHamdi (`hmod7an`), Group 05. Course 2026/2027. Extends Ayça’s preserved executed EDA and Hamdi’s shared preprocessing. See `block1/AUDIT.md` for branch evidence and the official rubric. Group members and Kaggle team identity must be confirmed by the group before Campus submission.\n\n[Original EDA](../01_data_loading_eda.ipynb) · [Shared preprocessing](../preprocessing/01_NLI_Preprocessing.ipynb)\n\nDeadline: 13 December 2026 before 23:59 Europe/Madrid. Defense: 14–15 December. Block 2 is a separate required deliverable.'),
        md('## Setup and official data\n\nLocal: install `requirements-block1.txt` and run from the repository root. Colab: this cell obtains the reviewed code revision and installs dependencies. Upload the official competition ZIP or set `NLI_DATA_DIR` to the official CSV directory. No test labels are accepted. A CPU is sufficient. Initial package/tagger downloads need Internet; tagger weights can be attached as offline NLTK resources.'),
        code(f'''from pathlib import Path
import os, sys, subprocess, zipfile
REVISION = {revision!r}
if not Path('block1/experiment.py').exists():
    if Path('../block1/experiment.py').exists():
        os.chdir('..')
    else:
        subprocess.run(['git','clone','https://github.com/Aasta-EB/Group05-_KaggleCompetition.git','uclm_block1'],check=True)
        os.chdir('uclm_block1')
        subprocess.run(['git','checkout',REVISION],check=True)
if 'google.colab' in sys.modules:
    subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements-block1.txt'],check=True)
DATA_DIR = Path(os.environ.get('NLI_DATA_DIR','data'))
if not (DATA_DIR/'train.csv').exists():
    from google.colab import files
    uploaded = files.upload()
    archive = next(n for n in uploaded if n.endswith('.zip'))
    DATA_DIR.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(archive) as z:
        for name in ['train.csv','test.csv','sample_submission.csv']:
            (DATA_DIR/name).write_bytes(z.read(name))
assert all((DATA_DIR/n).exists() for n in ['train.csv','test.csv','sample_submission.csv'])
sys.path.insert(0, str(Path.cwd()))
print('Official CSV inputs found. Code revision:', REVISION)'''),
        md('## Validation and representation\n\nWe reuse the fixed 9,667/2,453 split, grouping by NFKC/whitespace-normalized and casefolded premise. No identical normalized premise crosses partitions. A full unique-premise character-similarity audit supplements exact checks; translations and paraphrases may remain. Raw sentences are retained. Nothing mechanically removes negation, punctuation or numbers. Missing text is represented by an empty normalized string plus an indicator; missing labels/IDs are rejected.\n\nPremise and hypothesis receive separate word (1–2) and character (3–5) TF-IDF blocks. We compare direct sparse text, chi-square selection and 64-component SVD. Pair features extend Ayça’s overlap, negation, number and length analyses. English/Russian frozen POS taggers supply role frequencies and absolute differences; other languages are masked explicitly. This is partial multilingual POS coverage. Trees need no scaling. Every learned transformation is fitted inside training, including inside CV folds.'),
        md('## Execute training-only selection, then frozen validation\n\nThe grouped search was executed and its complete fold/candidate results are retained. By default this notebook reloads that frozen selection and freshly refits/evaluates the selected Tree and Forest; other comparison rows retain their original executed results; set REPEAT_SEARCH=True to rerun the entire search. Three StratifiedGroupKFold folds within training; seed 42. Each representation tests 17 fixed Decision Tree candidates spanning criterion, depth, split/leaf size, feature subsampling, class weights and pruning. Three Random Forest candidates provide a distinct supervised algorithm. Numeric and no-POS ablations are diagnostic. Only candidates with TF-IDF and POS are eligible for the final model.\n\nSelection uses mean inner-CV accuracy, macro-F1 as tie-breaker, **before** validation. The validation results below do not trigger another search. The unconstrained baseline demonstrates overfitting. This bounded search does not establish a global optimum.'),
        code("from block1.experiment import run, reproduce_frozen\nfrom block1.reporting import build_report\nOUTPUT = Path('artifacts/notebook_run')\nREPEAT_SEARCH = False  # True reruns all grouped-CV candidates; False refits the selected Tree and Forest, verifying predictions.\nresults = run(DATA_DIR, OUTPUT) if REPEAT_SEARCH else reproduce_frozen(DATA_DIR, OUTPUT)\nmodels = build_report(OUTPUT)\nprint('Frozen selection:', models)\ndisplay(results)"),
        md('## Data quality and reproducibility evidence'),
        code("import json, pandas as pd\nfrom IPython.display import display, Image, Markdown\nquality = json.loads((OUTPUT/'data_quality.json').read_text(encoding='utf-8'))\nprint(json.dumps(quality, indent=2, ensure_ascii=False))\ndisplay(pd.read_csv(OUTPUT/'split_language_counts.csv'))\ndisplay(pd.read_csv(OUTPUT/'split_class_proportions.csv'))\nprint((OUTPUT/'execution.json').read_text(encoding='utf-8'))"),
        md('## Comparison, ablation and overfitting\n\nAccuracy reflects the competition metric; macro-F1 gives each class equal weight. POS/no-POS matched ablations use identical tree settings and fold IDs. Small score differences are not evidence of statistical significance.'),
        code("display(Image(filename=str(OUTPUT/'comparison.png')))\ndisplay(Image(filename=str(OUTPUT/'overfitting.png')))\ndisplay(pd.read_csv(OUTPUT/'matched_pos_ablation.csv'))\ncv = pd.read_csv(OUTPUT/'cv_results.csv')\ndisplay(cv.head(15))"),
        md('## Per-class metrics, language performance and real errors\n\nLanguage subsets are small; report counts and avoid strong rankings. English dominates, and POS is unavailable for 13 languages. Lexical overlap is not entailment: changed numbers, subjects, time or scope can reverse the relationship. Coarse counts cannot perform compositional reasoning.'),
        code("for name in [models['best_dt'], models['best_rf']]:\n    print(name)\n    report = json.loads((OUTPUT/f'{name}_classification_report.json').read_text())\n    display(pd.DataFrame(report).T)\n    display(Image(filename=str(OUTPUT/f'{name}_confusion_matrix.png')))\n    display(pd.read_csv(OUTPUT/f'{name}_language_metrics.csv'))\n    display(pd.read_csv(OUTPUT/f'{name}_feature_importance.csv').head(20))\n    errors = pd.read_csv(OUTPUT/f'{name}_errors.csv')\n    with pd.option_context('display.max_colwidth', None):\n        display(errors[errors.language.eq('English')].groupby(['label','prediction']).head(1))"),
        md('## Full-data refit and submission checks\n\nThe pipeline above refits the CV-selected model on all 12,120 labeled rows and predicts all 5,195 test examples. This local execution is **not** a confirmed Kaggle notebook run or submission. Use the separate self-contained Kaggle notebook to generate the official platform output, then retain notebook version, date, score and ranking. Do not replace the group’s declared final submission without approval.'),
        code("submission = pd.read_csv(OUTPUT/'submission.csv')\nsample = pd.read_csv(DATA_DIR/'sample_submission.csv')\nassert submission.shape == (5195,2)\nassert list(submission.columns) == ['id','prediction']\nassert submission.id.equals(sample.id) and submission.id.is_unique\nassert submission.prediction.notna().all() and set(submission.prediction) <= {0,1,2}\nprint((OUTPUT/'submission_provenance.json').read_text())\ndisplay(submission.head())\nprint('All submission schema/ID checks passed; no Kaggle submission claimed.')"),
        md('## Discussion and simple English oral defense'),
        code("display(Markdown((OUTPUT/'RESULTS.md').read_text(encoding='utf-8')))"),
    ]
    nbf.write(nb,'block1/02_DecisionTree_Block1.ipynb')
    # Self-contained inference notebook: include auditable source, not a remote
    # import or opaque fitted model. The same code refits on official labels.
    source=Path('block1/experiment.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    functions='\n\n'.join(ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in {'write_json','sha','load_data','make_classifier','make_submission'})
    imports='''import json, hashlib, os
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
'''
    kaggle=nbf.v4.new_notebook(metadata=nb.metadata)
    kaggle.cells=[md('# UCLM Block 1 — reproducible Kaggle submission\n\nGroup 05 / Hamdi. Model selected by grouped CV, not test labels. Attach the official **Contradictory, My Dear Watson** competition data. CPU is sufficient. This notebook is self-contained and refits the selected pipeline on all labels.\n\nEnable Internet for first-time dependency/POS downloads, or attach matching NLTK English/Russian tagger resources and set `NLTK_DATA`. Keep the Kaggle notebook output filename `submission.csv`. The published session cap is two hours; actual Kaggle execution must still be confirmed. No existing group submission is selected or replaced by this notebook.'),
       code("import importlib.metadata, subprocess, sys\nPINS = ['numpy==2.4.4','pandas==3.0.2','scipy==1.17.1','scikit-learn==1.8.0','nltk==3.10.4','joblib==1.5.3','threadpoolctl==3.6.0']\ndef matches(pin):\n    name, version = pin.split('==')\n    try:\n        return importlib.metadata.version(name) == version\n    except importlib.metadata.PackageNotFoundError:\n        return False\nif not all(matches(pin) for pin in PINS):\n    subprocess.run([sys.executable,'-m','pip','install','-q',*PINS],check=True)\nimport sklearn, numpy, pandas, nltk\nprint({m.__name__:m.__version__ for m in [sklearn,numpy,pandas,nltk]})"),
       md('## Exact conservative preprocessing and predictive features\n\nSeparate word/character role blocks; selected/reduced text if chosen; pair features; real English/Russian POS. Other languages receive an explicit coverage flag. Pretrained POS taggers use no NLI labels. Models and vocabulary are fitted below on official labeled training data only.'),
       code(Path('block1/features.py').read_text(encoding='utf-8')),
       md('## Frozen selection and official-data full refit\n\nThe selected configuration below is copied from the executed training-only CV selection.json. It must not be changed based on public test feedback.'),
       code(imports+'\n'+functions),
       code(f'''SPEC = {selection['chosen']!r}
candidates = [Path(os.environ['NLI_DATA_DIR'])] if os.environ.get('NLI_DATA_DIR') else []
candidates += [p.parent for p in Path('/kaggle/input').rglob('train.csv')]
DATA_DIR = next((p for p in candidates if all((p/n).exists() for n in ['train.csv','test.csv','sample_submission.csv'])),None)
if DATA_DIR is None:
    raise FileNotFoundError('Attach the official competition data or set NLI_DATA_DIR.')
train, test, sample = load_data(DATA_DIR)
OUTPUT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('artifacts/kaggle_local_check')
with threadpool_limits(limits=2):
    submission = make_submission(train,test,sample,SPEC,OUTPUT)
assert list(submission.columns) == ['id','prediction'] and len(submission) == 5195
assert submission.id.equals(sample.id)
print((OUTPUT/'submission_provenance.json').read_text())
display(submission.head())
print('Saved:', OUTPUT/'submission.csv')'''),
       md('## Submission evidence to retain\n\nAfter a successful Kaggle Save Version run, submit **that notebook version’s** output through Kaggle. Record the version URL/number, execution time, submission date, accuracy and leaderboard position. Confirm the team name and explicitly agree on the group’s final submission before assessment. A locally generated CSV does not satisfy the platform-generation requirement.\n\nSources: [competition requirements](https://www.kaggle.com/c/contradictory-my-dear-watson/overview/frequently-asked-questions), [NLTK POS tagger](https://www.nltk.org/api/nltk.tag.perceptron.html).')]
    nbf.write(kaggle,'block1/03_Kaggle_Submission.ipynb')

if __name__=='__main__':
    build()
