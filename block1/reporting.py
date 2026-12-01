"""Create inspectable summaries from executed experiment artifacts only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def build_report(output_dir):
    out=Path(output_dir)
    results=pd.read_csv(out/'results.csv')
    cv=pd.read_csv(out/'cv_results.csv')
    selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))
    execution=json.loads((out/'execution.json').read_text(encoding='utf-8'))
    quality=json.loads((out/'data_quality.json').read_text(encoding='utf-8'))
    best_dt=cv[(cv.algorithm=='DecisionTree') & cv['pos'] & ~cv['mode'].isin(['numeric','svd'])].iloc[0]['name']
    best_rf=cv[cv.algorithm.eq('RandomForest')].iloc[0]['name']
    chosen=selection['chosen']['name']
    fig,ax=plt.subplots(figsize=(11,6))
    results.set_index('name')[['accuracy','macro_f1']].plot.barh(ax=ax)
    ax.set(xlabel='Held-out score',xlim=(0,1),title='Frozen comparison on the same 2,453 validation rows')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6))
    results.set_index('name')[['train_accuracy','accuracy']].plot.barh(ax=ax)
    ax.set(xlabel='Accuracy',xlim=(0,1),title='Training vs unseen-premise validation: overfitting diagnostic')
    fig.tight_layout();fig.savefig(out/'overfitting.png',dpi=150);plt.close(fig)
    a=cv[cv.name.str.startswith('DT_combined_pos_')].copy()
    b=cv[cv.name.str.startswith('DT_combined_noPOS_')].copy()
    for frame in [a,b]: frame['candidate']=frame.name.str.rsplit('_',n=1).str[-1].astype(int)
    ablation=a[['candidate','cv_accuracy','cv_macro_f1']].merge(b[['candidate','cv_accuracy','cv_macro_f1']],on='candidate',suffixes=('_POS','_noPOS'))
    ablation['accuracy_delta_POS']=ablation.cv_accuracy_POS-ablation.cv_accuracy_noPOS
    ablation.to_csv(out/'matched_pos_ablation.csv',index=False)
    lines=['# Executed Block 1 results','',
           'All figures below come from executed experiments. Finalists and the submission model were frozen by training-only grouped CV before validation evaluation.',
           '',f'Fixed split: 9,667 training / 2,453 validation; seed 42. Three grouped CV folds. {selection["candidates"]} candidates. Source and split hashes are in data_quality.json.',
           '', '| Experiment | Accuracy | Macro-F1 | Train accuracy | Fit seconds |',
           '| --- | ---: | ---: | ---: | ---: |']
    for r in results.itertuples():
        lines.append(f'| {r.name} | {r.accuracy:.4f} | {r.macro_f1:.4f} | {r.train_accuracy:.4f} | {r.fit_seconds:.1f} |')
    lines += ['',f'**Submission model selected by inner CV:** `{chosen}`.',
        f'**Best rubric-compliant Decision Tree by inner CV:** `{best_dt}`.',
        f'**Best Random Forest by inner CV:** `{best_rf}`.',
        '',f'Current local execution: {execution["total_seconds"]:.1f} seconds. '+('This run freshly refits/evaluates the selected Tree and Forest and verifies their predictions; other comparison rows and the grouped search retain their original executed evidence. Original full search/evaluation/refit run: '+f'{execution["original_search_execution"]["total_seconds"]:.1f} seconds.' if execution.get('search_recomputed_this_run') is False else 'Runtime includes feature construction, grouped search, evaluation, and full-data refit; package downloads are excluded.'),
        '', '## Model selection and interpretation', '',
        'Each Decision Tree representation tests 17 predetermined candidates (including a genuine unconstrained baseline). The Random Forest tests three candidates. Selection maximizes mean grouped-CV accuracy, then macro-F1. Search spans criterion, depth, split/leaf size, feature subsampling, class weights and ccp_alpha. Entropy is tested alongside Gini; log_loss is equivalent to entropy for this estimator and is not redundantly searched.',
        '', 'Word/character n-grams are represented separately for premise and hypothesis. Direct sparse, chi-square selected and 64-component SVD text features are compared. Pair lengths, overlap, negation, numbers, language one-hot and supported POS families are appended. Trees need no scaling. Every learned transform, including chi-square selection, is fitted separately inside its training fold.',
        '', 'The CSV matched_pos_ablation.csv compares POS/no-POS combined features under each identical tree parameter setting and fold allocation. It measures incremental predictive utility; a negative result remains valid. Numeric-only models are diagnostic and cannot satisfy the n-gram requirement on their own.',
        '', f'Mean POS-minus-no-POS CV accuracy across the 17 matched settings: {ablation.accuracy_delta_POS.mean():+.4f}. This average across settings is descriptive, not a significance test.',
        '', 'The train/validation gap reveals overfitting. Shallow trees, minimum leaf counts and pruning constrain complexity; overly aggressive regularization can underfit. Random search is bounded and does not establish a globally optimal tree. Random parameter combinations do not isolate the causal effect of pruning or class weights.',
        '', 'SVD results are retained for comparison, but SVD is excluded from deployment selection because its first-fold feature build took 826.69 seconds. Later folds were faster; the outlier does not prove that SVD is always slow. Selected sparse text offers a more predictable implementation here. The completed CV folds were preserved across an interruption and only missing fits were resumed before any validation evaluation.',
        '', 'Accuracy weights every example equally. Macro-F1 weights each class equally, so it penalizes poor neutral/contradiction recall even when the most frequent class is predicted well. Class frequencies are close but not identical. Per-class reports, not accuracy alone, establish whether this trade-off occurred.',
        '', '## Errors and language limitations','']
    for name in [best_dt,best_rf]:
        report=json.loads((out/f'{name}_classification_report.json').read_text())
        cm=pd.read_csv(out/f'{name}_confusion_matrix.csv',index_col=0)
        off=cm.copy()
        for i in range(3): off.iloc[i,i]=0
        pair=max(((int(off.iloc[i,j]),i,j) for i in range(3) for j in range(3) if i!=j))
        lines += [f'### {name}', '', f'Most frequent directed error: **{cm.index[pair[1]]} → {cm.columns[pair[2]]}**, {pair[0]} examples.',
                  '', '| Class | Precision | Recall | F1 | Support |','| --- | ---: | ---: | ---: | ---: |']
        for label in cm.index:
            v=report[label];lines.append(f'| {label} | {v["precision"]:.4f} | {v["recall"]:.4f} | {v["f1-score"]:.4f} | {int(v["support"])} |')
        errors=pd.read_csv(out/f'{name}_errors.csv')
        # Fixed source-order sample per directed English error, no fabricated pairs.
        examples=errors[errors.language.eq('English')].groupby(['label','prediction'],sort=True).head(1)
        lines += ['', 'Actual errors (fixed first English example per directed confusion):','']
        for r in examples.itertuples():
            lines += [f'- ID `{r.id}`; true={r.label}, predicted={r.prediction}. Premise: {r.premise} Hypothesis: {r.hypothesis}']
        if name==best_dt:
            explanations={
                'b3c705a914':'“proving them right” and “showing that they were correct” are paraphrases. Token and count features do not represent that equivalence directly.',
                'a14e13370f':'The premise says the cities remained unlinked by rail, which supports the negated hypothesis. The cue lexicon misses the negative meaning of “unlinked”; this illustrates why a hypothesis-only negation cue can mislead.',
                'e0620a1cf3':'The hypothesis adds “for hundreds of years”, an unsupported duration. Shared names and strong overlap do not entail that new temporal claim.',
                '80f6ac92a4':'“We need to look at” conflicts with “completely ignore”. This contrast is carried by meaning rather than a simple explicit “not” marker.',
                '9832b523a0':'Paying someone for gardening does not establish a lifelong attitude toward gardening. The word “never” is a strong dataset cue, but it does not by itself make this neutral hypothesis a contradiction.',
            }
            lines += ['', 'Inspection-based explanations (hypotheses about the failure mechanism, not proven causal attributions):','']
            for identifier,explanation in explanations.items():
                if identifier in set(errors.id):
                    lines.append(f'- `{identifier}`: {explanation}')
        language=pd.read_csv(out/f'{name}_language_metrics.csv').sort_values('count',ascending=False)
        lines += ['', '| Language | n | Accuracy | Macro-F1 |','| --- | ---: | ---: | ---: |']
        for r in language.itertuples():
            lines.append(f'| {r.language} | {r.count} | {r.accuracy:.4f} | {r.macro_f1:.4f} |')
    lines += ['', 'Lexical overlap and negation are imperfect cues: high overlap can coexist with a changed subject, number, time or scope; new detail can be neutral rather than contradiction. Sparse n-grams and coarse POS counts do not model compositional logic or world knowledge. Read the actual examples above before attributing an individual error to a cue. Word boundaries are heuristic (especially for Indic scripts, Chinese and Thai); character n-grams help but vocabulary caps can still favor English. NFKC can change compatibility characters, which is why the original text is retained.',
        '', f'POS training coverage is {quality["pos_training_coverage"]:.1%} (English/Russian); the remaining 13 languages are masked explicitly. This limits multilingual syntactic information. English dominates the dataset. Non-English validation subsets are small (see counts); row-level Wilson intervals in language CSVs are descriptive and ignore within-premise correlation. Do not rank language quality confidently from these subsets.',
        '', f'The complete character-similarity audit flags {quality["near_duplicate_unique_validation_premises_ge_095"]} unique validation premise at cosine ≥0.95. Exact normalized premise overlap is zero; translated or semantically related premises can remain. The official test contains reused training premises, so unseen-premise validation and leaderboard accuracy measure somewhat different conditions.',
        '', '## Competition evidence', '',
        'submission.csv is generated by a full-labeled-data refit of the CV-selected model and checked against all 5,195 official test IDs. This is a local artifact until regenerated inside a Kaggle Notebook. No Kaggle score, ranking, submitted version or date has been confirmed. Browser access timed out and no local Kaggle credentials were available. No existing group final submission was altered.',
        '', '## Simple English defense notes','',
        '- Decision Tree was my assigned classifier. It is interpretable and supports nonlinear interactions between text and linguistic features.',
        '- A tree asks a sequence of feature-threshold questions. Each split reduces class impurity, and a leaf predicts a class from its training examples.',
        '- We reused the saved split and kept all examples with the same normalized premise together. This tests unseen premises and keeps group comparisons fair.',
        '- TF-IDF represents word and character patterns. POS represents grammatical distributions. Premise and hypothesis have separate feature blocks because the relation is directional.',
        '- We tuned parameters using three grouped folds inside training. Validation was reserved for one frozen comparison, and we did not use test labels.',
        '- Depth limits, minimum leaf sizes and cost-complexity pruning reduce overfitting. The unconstrained baseline shows why training accuracy alone is misleading.',
        '- Accuracy measures correct predictions; macro-F1 checks that all three classes are treated well. We report both and examine real errors.',
        '- Improvements could include verified POS coverage for more languages, better pair interactions and a larger nested evaluation. Multilingual contextual embeddings could help, but their training history and computational cost must be disclosed.',
        '', '## Final delivery still requiring the group', '',
        'Run the standalone notebook in Kaggle, confirm the platform runtime, submit from that notebook output, retain score/version/date/ranking evidence, and explicitly declare the final group submission. Add the group member list and Kaggle team identity once independently confirmed. Complete Block 2 and upload both blocks together to Campus by 13 December 2026 before 23:59 Europe/Madrid.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'best_dt':best_dt,'best_rf':best_rf,'chosen':chosen}
