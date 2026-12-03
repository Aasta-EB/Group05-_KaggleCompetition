"""Rebuild the private Kaggle runtime resource bundle from official sources."""
import hashlib,json,shutil,subprocess,sys,zipfile
from pathlib import Path
import nltk

PINS=['numpy==2.4.4','pandas==3.0.2','scipy==1.17.1','scikit-learn==1.8.0','nltk==3.10.4','joblib==1.5.3','threadpoolctl==3.6.0',
      'python-dateutil==4.0.0','regex==2026.12.2','click==8.5.1','defusedxml==0.7.1','tqdm==4.70.1','tzdata==2026.6','colorama==0.4.6']

def build(root=Path('artifacts/kaggle_offline')):
    root.mkdir(exist_ok=True,parents=True)
    command=[sys.executable,'-m','pip','download','--only-binary=:all:','--platform','manylinux_2_28_x86_64','--platform','manylinux_2_27_x86_64',
       '--platform','manylinux2014_x86_64','--platform','manylinux_2_17_x86_64','--python-version','313','--implementation','cp','--abi','cp313','--dest',str(root/'wheels'),*PINS]
    subprocess.run(command,check=True)
    for language in ['eng','rus']:
        name='averaged_perceptron_tagger_'+language
        try:resource=Path(nltk.data.find('taggers/'+name).path)
        except LookupError:
            nltk.download(name,quiet=True,raise_on_error=True);resource=Path(nltk.data.find('taggers/'+name).path)
        shutil.copytree(resource,root/'nltk_data/taggers'/name,dirs_exist_ok=True)
    expected=json.loads(Path('block1/offline_resource_manifest.json').read_text(encoding='utf-8'))
    for relative,digest in expected['files'].items():
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==digest, 'Resource version changed: '+relative
    (root/'RESOURCE_MANIFEST.json').write_text(json.dumps(expected,indent=2),encoding='utf-8')
    archive=root.parent/'uclm_block1_offline_runtime.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in root.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(root))
    return archive

if __name__=='__main__':print(build())
