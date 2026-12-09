"""Build an executable local/Colab notebook without embedding private credentials."""
import json
import subprocess
from pathlib import Path
import nbformat as nbf


def build():
    root = Path.cwd()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    team = json.loads((root / 'block1/team_metadata.json').read_text(encoding='utf-8'))
    members = '; '.join(f"{m['name']} ({m['kaggle']})" for m in team['members'])
    setup = '''from pathlib import Path
import os, sys, subprocess, zipfile
IN_COLAB='google.colab' in sys.modules
if IN_COLAB:
    ROOT=Path('/content/ML_UCLM')
    if not ROOT.exists():
        subprocess.run(['git','clone','--branch','Hamdi-Branch','https://github.com/Aasta-EB/Group05-_KaggleCompetition.git',str(ROOT)],check=True)
    os.chdir(ROOT)
    subprocess.run(['git','checkout',SOURCE_REVISION],check=True)
    ENV=ROOT/'artifacts/block2_env'
    # Colab may omit ensurepip; virtualenv seeds pip without changing imported libraries.
    subprocess.run([sys.executable,'-m','pip','install','--quiet','virtualenv'],check=True)
    subprocess.run([sys.executable,'-m','virtualenv','--system-site-packages',str(ENV)],check=True)
    PYTHON=str(ENV/'bin/python')
    subprocess.run([PYTHON,'-m','pip','install','torch==2.15.0','--index-url','https://download.pytorch.org/whl/cpu'],check=True)
    subprocess.run([PYTHON,'-m','pip','install','-r','requirements-block2.txt'],check=True)
else:
    ROOT=Path.cwd()
    if not (ROOT/'block2').exists() and (ROOT.parent/'block2').exists(): ROOT=ROOT.parent
    os.chdir(ROOT)
    ENV=ROOT/'artifacts/block2_env'
    PYTHON=str(ENV/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))
    assert Path(PYTHON).exists(), 'Create the isolated environment and install requirements-block2.txt first.'
DATA=ROOT/'data'
DATA.mkdir(exist_ok=True)
# Also accept official CSVs uploaded through Colab's Files panel.
import shutil
for filename in ['train.csv','test.csv','sample_submission.csv']:
    candidate=Path('/content')/filename
    if not (DATA/filename).exists() and candidate.exists():
        shutil.copy2(candidate,DATA/filename)
if not all((DATA/n).exists() for n in ['train.csv','test.csv','sample_submission.csv']):
    if not IN_COLAB: raise FileNotFoundError('Place the official competition CSVs in data/.')
    from google.colab import files
    print('Upload the official competition ZIP or its three CSV files; no credentials are needed.')
    uploaded=files.upload()
    for name,content in uploaded.items():
        if name.endswith('.zip'):
            import io
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                for entry in archive.namelist():
                    base=Path(entry).name
                    if base in {'train.csv','test.csv','sample_submission.csv'}:
                        (DATA/base).write_bytes(archive.read(entry))
        elif Path(name).name in {'train.csv','test.csv','sample_submission.csv'}:
            (DATA/Path(name).name).write_bytes(content)
OUT=ROOT/'artifacts/block2'
def run(module,*arguments):
    subprocess.run([PYTHON,'-u','-m',module,*arguments],check=True,cwd=ROOT)
run('block2.experiment','prepare')
print('Official inputs, original split and fixed experiment plan verified.')
'''
    notebook = nbf.v4.new_notebook(metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    notebook.cells = [
        md('# Block 2 — BERTopic and predictive integration\n\n**Group05!** · '+members+'\n\nThis notebook reuses the audited Block 1 pipeline and original 9,667/2,453 split. It runs two train-only BERTopic configurations and a controlled Random Forest comparison.\n\n[Repository](https://github.com/Aasta-EB/Group05-_KaggleCompetition/tree/Hamdi-Branch) · [Competition data](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)\n\nUse a fresh Colab runtime with Internet access, or the documented local environment. CPU is sufficient. Initial setup downloads frozen public embedding weights; subsequent runs reuse their cached embeddings. No paid API or task fine-tuning is used.'),
        md('## Setup and source revision\n\nThe isolated child environment avoids replacing packages already imported by Colab. Upload only the official competition CSVs or ZIP if requested. No Kaggle credentials are needed. Seeds, model revision, clustering settings and classifier parameters are fixed before validation. Large models/caches remain outside Git.'),
        code('SOURCE_REVISION='+repr(revision)+'\n'+setup),
        md('## Corpus and frozen embeddings\n\nEach document is `Premise: ... / Hypothesis: ...`. Both roles remain distinguishable; topic models describe the pair’s content, not whether it is logically valid. We keep all languages and examples to match Block 1. Exact duplicate training pairs would be fitted once and mapped back; repeated premises with different hypotheses remain. Premise grouping separates training and validation.\n\nThe frozen multilingual MiniLM model produces 384-dimensional vectors. Its documented multilingual training list covers 14 of our 15 languages; Swahili is not listed, so quality there is uncertain. Prior paraphrase/NLI ancestry and competition overlap cannot be ruled out. Validation only passes through this frozen encoder. The actual sequence-length limit and truncation count are recorded.'),
        code("run('block2.experiment','embeddings')\nimport json\nprint((OUT/'embedding_execution.json').read_text(encoding='utf-8'))\nprint((OUT/'plan.json').read_text(encoding='utf-8'))"),
        md('## Two BERTopic pipelines\n\nPCA learns a 50-dimensional projection from unique training embeddings only. Both algorithms receive the identical projection. HDBSCAN uses density and may mark outliers as -1; minimum cluster size 45 avoids focusing on very small training groups. K-means uses 20 clusters, a fixed exploratory resolution unrelated to the three NLI labels. Neither setting is chosen from validation performance.\n\nBERTopic combines embeddings, clustering and c-TF-IDF topic words. The vectorizer and c-TF-IDF use training texts only. The short fixed English stop list affects topic representation only, never the original NLP features. Unicode word tokenization is limited for Chinese/Thai. UMAP is optional and is not used here; PCA was chosen for simple train-only fitting and reproducibility.'),
        code("run('block2.experiment','topics')\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\ndisplay(pd.read_csv(OUT/'topic_comparison.csv'))\nfor name in ['HDBSCAN','KMeans']:\n    display(pd.read_csv(OUT/f'{name}_topic_info.csv').head(12))"),
        md('## Controlled classifier comparison and ROC\n\nThe baseline freshly trains the same Block 1 TF-IDF/pair/POS features and 240-tree Forest. An assertion requires identical baseline validation predictions. Each additional arm appends training-fitted one-hot topic identities, including an explicit outlier category. K-means IDs are not probabilities and are not numeric magnitudes.\n\nThe same 9,667 training examples, 2,453 validation examples, RF settings and seed are used. No tuning follows validation. Accuracy and macro-F1 describe hard predictions; one-vs-rest ROC and AUROC use continuous class probabilities. A missing class would make its ROC undefined; all three are present in this saved split. Extra columns also change the RF sqrt feature-sampling pool, which limits causal attribution.'),
        code("run('block2.experiment','classify')\nrun('block2.reporting')\nrun('block2.verify')\ndisplay(pd.read_csv(OUT/'integration_results.csv'))\nfor name in ['baseline','HDBSCAN','KMeans']:\n    display(pd.DataFrame(json.loads((OUT/f'{name}_classification_report.json').read_text())).T)\n    print(name,'per-class AUROC:',(OUT/f'{name}_auroc.json').read_text())\n    display(Image(filename=str(OUT/f'{name}_confusion_matrix.png')))\n    display(Image(filename=str(OUT/f'{name}_roc.png')))"),
        md('## Topic interpretation, languages and classifier errors\n\nThe tables retain every topic and sample count. Compare sizes, words and documents before assigning semantic names. A high language association may reveal language clusters rather than content. Small groups support examples, not strong performance rankings. Inspect baseline and extended errors on the same examples.'),
        code("display(Image(filename=str(OUT/'topic_sizes.png')))\nfor name in ['HDBSCAN','KMeans']:\n    display(Image(filename=str(OUT/f'{name}_topic_class_distribution.png')))\n    display(Image(filename=str(OUT/f'{name}_topic_language_distribution.png')))\n    display(Image(filename=str(OUT/f'{name}_errors_by_topic.png')))\n    display(pd.read_csv(OUT/f'{name}_validation_errors_by_topic.csv'))\n    display(pd.read_csv(OUT/f'{name}_language_metrics.csv'))\nfor topic in json.loads((OUT/'topic_inspection.json').read_text(encoding='utf-8')):\n    print(topic['algorithm'],'topic',topic['topic'],'n=',topic['n'])\n    print('Words:',topic['top_words'])\n    print('Language counts:',topic['languages'],'Class counts:',topic['classes'])\n    with pd.option_context('display.max_colwidth',None): display(pd.DataFrame(topic['examples']))\ndisplay(Markdown((OUT/'RESULTS.md').read_text(encoding='utf-8')))\ndiscussion=Path('block2/TOPIC_DISCUSSION.md')\nif discussion.exists():\n    if IN_COLAB: display(Markdown('### Local CPU reference discussion — local counts, not current Colab metrics'))\n    display(Markdown(discussion.read_text(encoding='utf-8')))"),
        md('## Reproducibility and delivery\n\nThe outputs above are retained so assessment does not require rerunning downloads. `block2/results/` contains the checked compact evidence; `artifacts/block2/` contains large embeddings, fitted topic models and training-only classifiers. See `block2/README.md` for the file map and rubric checklist. The Block 1 Kaggle submission stays unchanged unless a separate justified final submission is selected. Improvement is not mandatory for Block 2. All members should be able to explain the corpus, frozen encoder, train-only PCA/topics, clustering difference, c-TF-IDF, categorical encoding, ROC probabilities and observed limitations.'),
        code("print((OUT/'environment.json').read_text())\nprint((OUT/'verification.json').read_text())\nif IN_COLAB:\n    import shutil\n    delivery=Path('/content/Group05_Block2_outputs')\n    delivery.mkdir(exist_ok=True)\n    for path in OUT.iterdir():\n        if path.suffix in {'.csv','.json','.png','.md'}: shutil.copy2(path,delivery/path.name)\n    archive=shutil.make_archive(str(delivery),'zip',delivery)\n    print('Compact output archive:',archive)\n    print('Use File > Download > Download .ipynb to retain the executed notebook as well.')"),
    ]
    nbf.write(notebook, root/'block2/04_BERTopic_Block2.ipynb')


if __name__ == '__main__':
    build()
