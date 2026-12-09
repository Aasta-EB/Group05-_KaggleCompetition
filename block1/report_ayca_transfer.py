"""Build the comparison table and executed review notebook from recorded fits."""
import json
from pathlib import Path
import nbformat
from nbclient import NotebookClient
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'block1/ayca_transfer_results'


def build():
    metrics=json.loads((OUT/'metrics.json').read_text())
    evidence_path=OUT/'kaggle/submission_evidence.json'
    evidence=json.loads(evidence_path.read_text()) if evidence_path.exists() else None
    score=evidence['public_score'] if evidence else None
    score_text=f'{score:.3%}' if score is not None else 'Not submitted'
    baseline=pd.read_csv(ROOT/'block1/refinement_results/RandomForest_legacy_selected2500_1_predictions.csv')
    transferred=pd.read_csv(OUT/'validation_predictions.csv')
    probabilities=transferred[[f'probability_{k}' for k in range(3)]].to_numpy()
    assert np.isfinite(probabilities).all() and (probabilities>=0).all()
    assert np.allclose(probabilities.sum(axis=1),1)
    assert np.array_equal(probabilities.argmax(axis=1),transferred.prediction)
    assert np.isclose(accuracy_score(transferred.label,transferred.prediction),metrics['accuracy'])
    assert np.isclose(f1_score(transferred.label,transferred.prediction,average='macro'),metrics['macro_f1'])
    assert len(pd.read_csv(OUT/'cv_results.csv'))==3
    official=pd.read_csv(ROOT/'data/sample_submission.csv')
    submission=pd.read_csv(OUT/'submission.csv')
    assert submission.id.equals(official.id) and submission.prediction.isin([0,1,2]).all()
    assert baseline.id.is_unique and transferred.id.is_unique and set(baseline.id)==set(transferred.id)
    paired=baseline[['id','label','prediction']].merge(transferred[['id','label','prediction']],on='id',suffixes=('_original','_ayca'),validate='one_to_one')
    assert paired.label_original.equals(paired.label_ayca)
    original_ok=paired.label_original.eq(paired.prediction_original)
    ayca_ok=paired.label_ayca.eq(paired.prediction_ayca)
    paired['original_correct']=original_ok
    paired['ayca_features_correct']=ayca_ok
    paired.to_csv(OUT/'paired_predictions.csv',index=False)
    table=pd.DataFrame([
        {'model':'RF240 + Hamdi features','validation_accuracy':accuracy_score(baseline.label,baseline.prediction),
         'validation_macro_f1':f1_score(baseline.label,baseline.prediction,average='macro'),'kaggle_public_accuracy':.54687},
        {'model':'RF240 + Ayca MLP/LaBSE features','validation_accuracy':metrics['accuracy'],
         'validation_macro_f1':metrics['macro_f1'],'kaggle_public_accuracy':score},
        {'model':'Ayca MLP + LaBSE (Kaggle reference)','validation_accuracy':None,
         'validation_macro_f1':None,'kaggle_public_accuracy':.58113}])
    table.to_csv(OUT/'comparison.csv',index=False)
    comparison={'both_correct':int((original_ok & ayca_ok).sum()),'only_original_correct':int((original_ok & ~ayca_ok).sum()),
        'only_ayca_features_correct':int((~original_ok & ayca_ok).sum()),'both_wrong':int((~original_ok & ~ayca_ok).sum()),
        'accuracy_difference_percentage_points':100*(metrics['accuracy']-table.iloc[0].validation_accuracy),
        'same_validation_ids':True,'same_labels':True,'not_a_new_blind_holdout':True}
    (OUT/'paired_comparison.json').write_text(json.dumps(comparison,indent=2))
    raw=pd.read_csv(ROOT/'data/train.csv')
    errors=transferred[transferred.label.ne(transferred.prediction)].merge(raw[['id','premise','hypothesis']],on='id',validate='one_to_one')
    errors.to_csv(OUT/'errors.csv',index=False)
    text=f'''# Random Forest on Ayça's features

This is Hamdi's fixed Random Forest (240 trees, leaf size 2, sqrt feature sampling, seed 42)
with the exact feature builder used by Ayça's MLP + LaBSE, Kaggle version 379906921.
Ayça receives credit for her feature code and frozen caches. Only the classifier changes
relative to her pipeline. Relative to Hamdi's old pipeline, the complete representation changes.

## Recorded results

| Pipeline | Validation Accuracy | Validation Macro-F1 | Kaggle public accuracy |
|---|---:|---:|---:|
| RF240, original features | 54.6678% | 54.1815% | 54.687% |
| RF240, Ayça features | {metrics['accuracy']:.4%} | {metrics['macro_f1']:.4%} | {score_text} |
| Ayça MLP + LaBSE | Not verified here | Not verified here | 58.113% |

The transferred representation changes validation accuracy by
{comparison['accuracy_difference_percentage_points']:+.3f} percentage points.
This is a fixed-model feature-transfer experiment, not a newly tuned optimum.
The validation has been viewed in earlier studies, so it is not a new blind test.
Kaggle public scores and local validation are separate evaluations.

## What was held constant

- Same 9,667 training and 2,453 validation IDs, labels, and RF settings.
- Three saved grouped CV folds from the original experiment. TF-IDF, scaling and
  whitened 256-dimensional LaBSE PCA are fitted inside each training fold only.
- Frozen cached LaBSE vectors and Stanza tags are reused without label training.
- Four TF-IDF blocks (word 1–2 and char_wb 2–4, 10,000 maximum each),
  numeric pair/POS features, language one-hot, and LaBSE pair PCA.
- Swahili has no cached Stanza tags. The LaBSE/POS cache provenance is inherited
  from the teammate's notebook; no claim of independently auditing pretraining overlap.
- No settings were selected using the new validation or Kaggle result.

## Files and reproduction

Run `python -m block1.ayca_transfer`, then `python -m block1.report_ayca_transfer`.
Download the original notebook and all outputs from
https://www.kaggle.com/code/ayagrgl/group05-block1-mlp-histgb-labse/output
before running. The runner uses Downloads under Dropbox/PC by default and copies
the originals to ignored `artifacts/ayca_transfer/`. A first run requires those
downloads; caches are not committed. The source definitions retained here are
extracted from the downloaded notebook, with setup and credential cells excluded.

`plan.json` records original file hashes and fixed protocol; `cv_results.csv`
contains actual three-fold results; `metrics.json`, `classification_report.json`,
`language_metrics.csv`, `confusion_matrix.*`, `validation_predictions.csv`,
`paired_predictions.csv`, and `errors.csv` contain evaluation evidence.
`submission.csv` is the full-data refit prediction file for 5,195 test examples.
`full_fit.json` records the local fit's hash. Check `kaggle/submission_evidence.json`
for the current platform submission status and score. `08_Kaggle_RF_Ayca_Executed.ipynb`
retains the actual Kaggle execution. The Kaggle-generated CSV and platform metrics
are in `kaggle/`; all 5,195 test and 2,453 validation hard predictions match local.
CSV byte hashes differ only because Windows uses CRLF and Kaggle uses LF.

The new pipeline improves local validation but scores lower on Kaggle than both
the original forest and Ayça's MLP. This is not a failed execution, and the score
is not replaced by the validation accuracy. Representation changes may behave
differently across evaluation samples; the score alone does not establish a cause.
This experiment is not automatically declared the group's final submission.

Block 2's historical controlled comparison remains unchanged. This experiment
does not replace its baseline or attach topic results to a different representation.
'''
    (OUT/'README.md').write_text(text,encoding='utf-8')
    nb=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell('# RF240 on Ayça’s MLP + LaBSE features\n\nRecorded training results, source attribution and matched validation comparison. See `ayca_transfer_results/README.md` for the protocol. This review reads completed fit artifacts; it does not retrain.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\np = Path('ayca_transfer_results')\ndisplay(pd.read_csv(p/'comparison.csv'))\nprint(json.dumps(json.loads((p/'metrics.json').read_text()), indent=2))"),
        nbformat.v4.new_code_cell("display(pd.read_csv(p/'cv_results.csv'))\ndisplay(pd.read_csv(p/'language_metrics.csv'))\ndisplay(Image(filename=str(p/'confusion_matrix.png')))\nprint((p/'paired_comparison.json').read_text())"),
        nbformat.v4.new_code_cell("display(pd.read_csv(p/'errors.csv').head(6))\nprint((p/'full_fit.json').read_text())")],
        metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
    NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(ROOT/'block1')}}).execute()
    nbformat.write(nb,ROOT/'block1/06_RF_Ayca_Features_Comparison.ipynb')
    print(table.to_string(index=False))
    print(comparison)


if __name__=='__main__':
    build()
