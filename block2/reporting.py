"""Build figures and inspectable tables only from completed Block 2 experiments."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build(out='artifacts/block2'):
    out = Path(out)
    comparison = pd.read_csv(out / 'topic_comparison.csv')
    integration = pd.read_csv(out / 'integration_results.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    inspections = []
    for ax, name in zip(axes, ['HDBSCAN', 'KMeans']):
        info = pd.read_csv(out / f'{name}_topic_info.csv')
        top = info.sort_values('Count', ascending=False).head(15)
        ax.bar(top.Topic.astype(str), top.Count)
        ax.set(title=name+' — largest training topics', xlabel='Topic ID (-1 = outliers)', ylabel='Unique training pairs')
        words = json.loads((out / f'{name}_topic_words.json').read_text(encoding='utf-8'))
        assignments = pd.read_csv(out / f'{name}_train_assignments.csv')
        for topic in info[info.Topic >= 0].nlargest(3, 'Count').Topic:
            rows = assignments[assignments.topic.eq(topic)]
            examples = rows[rows.language.eq('English')].head(3)
            if len(examples) == 0:
                examples = rows.head(3)
            inspections.append(dict(algorithm=name, topic=int(topic), n=len(rows),
                top_words=[w for w, _ in words[str(topic)][:12]],
                languages=rows.language.value_counts().to_dict(),
                classes=rows.label.value_counts().sort_index().to_dict(),
                examples=examples[['id', 'premise', 'hypothesis', 'language', 'label']].to_dict('records')))
        for dimension in ['class', 'language']:
            counts = pd.read_csv(out / f'{name}_train_topic_{dimension}_counts.csv', index_col=0)
            fractions = counts.div(counts.sum(axis=1), axis=0)
            fractions.index = [f'{t} (n={n})' for t, n in zip(counts.index, counts.sum(axis=1))]
            fig2, ax2 = plt.subplots(figsize=(11, max(4, min(18, len(counts)*.28))))
            image = ax2.imshow(fractions.to_numpy(), aspect='auto', vmin=0, vmax=1, cmap='Blues')
            ax2.set_xticks(range(len(counts.columns)), counts.columns, rotation=70)
            ax2.set_yticks(range(len(counts)), fractions.index)
            ax2.set(title=f'{name}: training {dimension} fractions within each topic', xlabel=dimension, ylabel='Topic (row count)')
            fig2.colorbar(image, ax=ax2, label='Within-topic fraction')
            fig2.tight_layout(); fig2.savefig(out / f'{name}_topic_{dimension}_distribution.png', dpi=140); plt.close(fig2)
        errors = pd.read_csv(out / f'{name}_validation_errors_by_topic.csv', index_col=0)
        largest = errors.nlargest(15, 'n')
        fig2, ax2 = plt.subplots(figsize=(11, 5))
        x = np.arange(len(largest))
        ax2.bar(x-.2, largest.baseline_error_rate, width=.4, label='Baseline')
        ax2.bar(x+.2, largest.topic_error_rate, width=.4, label='With topics')
        ax2.set_xticks(x, [f'{i}\nn={n}' for i, n in zip(largest.index, largest.n)])
        ax2.set(title=f'{name}: validation errors by topic (largest groups)', xlabel='Topic and validation count', ylabel='Error rate', ylim=(0, 1))
        ax2.legend(); fig2.tight_layout(); fig2.savefig(out / f'{name}_errors_by_topic.png', dpi=140); plt.close(fig2)
    fig.tight_layout(); fig.savefig(out / 'topic_sizes.png', dpi=150); plt.close(fig)
    (out / 'topic_inspection.json').write_text(json.dumps(inspections, indent=2, ensure_ascii=False), encoding='utf-8')
    text = ['# Block 2 executed results', '',
        'These are held-out validation results, not Kaggle scores. The execution environment is recorded in environment.json and the notebook. The Block 1 competition submission remains separately documented.', '',
        '## Controlled design', '',
        'All 9,667 training pairs and the same 2,453 validation pairs are reused. One topic document is a concatenated premise/hypothesis pair with explicit roles. Exact duplicate training documents are fitted once; original row counts are retained for classification and analysis. Repeated premises in different pairs remain; premise grouping prevents cross-split exact premise overlap.', '',
        'A frozen 384-dimensional multilingual MiniLM encoder supplies embeddings. PCA is fitted on unique training embeddings only and retains 50 components. Both BERTopic pipelines receive the same projected arrays and the same vectorizer settings. Only clustering changes: density-based HDBSCAN versus fixed 20-cluster K-means. Topic words use c-TF-IDF; they describe content and do not define NLI classes.', '',
        'The unchanged Block 1 TF-IDF/pair/POS representation is fitted on training only. The 240-tree Forest settings and seed remain fixed. Topic IDs are one-hot encoded using training categories; unseen IDs are ignored, and HDBSCAN outliers are an explicit category. No membership-probability assumption is made for K-means.', '',
        '## Topic comparison', '', comparison.to_markdown(index=False), '',
        'Language NMI measures association with language; class NMI is a descriptive association, not evidence that topics are NLI labels. Inspect the language heatmaps and their row counts before assigning semantic names. HDBSCAN may identify outliers; K-means forces all training documents into a cluster.', '',
        '## Predictive integration', '', integration.to_markdown(index=False), '',
        'Classifier timings exclude shared feature extraction and embedding/topic preparation; these separate costs are recorded in the execution JSON files. Adding columns also changes the Forest’s sqrt feature-sampling pool, so the comparison measures the complete feature extension, not a pure causal topic effect.', '',
        'ROC uses the three continuous predict_proba columns in class order 0 entailment / 1 neutral / 2 contradiction. Per-class AUROC is retained in each *_auroc.json; macro-AUROC is the unweighted mean. Confusion matrices, per-class precision/recall/F1 and ROC plots are retained for all three arms.', '',
        '## Interpretation evidence', '',
        'topic_inspection.json retains the three largest non-outlier topics for each method: actual top words, documents, language counts and class counts. The companion TOPIC_DISCUSSION.md adds human-reviewed interpretations. Topic/error tables include all groups, even those too small for strong conclusions.', '',
        '## Limitations and oral defense', '',
        '- The multilingual encoder is pretrained, not trained by our group. Its paraphrase/NLI ancestry and possible overlap with public competition data cannot be excluded. There is no task fine-tuning here, and no external test answers are used.',
        '- The encoder has a sequence-length limit; the actual truncation count is recorded in embedding_execution.json. Long pairs may lose content.',
        '- A simple Unicode word tokenizer does not segment Chinese/Thai linguistically. The short fixed English stop list affects topic display only and can leave function words in other languages; topic names must be interpreted cautiously.',
        '- The model documentation lists 50+ languages, covering 14 of this corpus\'s 15 language codes; Swahili is not listed. Swahili remains in both comparison arms for consistency, but its embedding quality is unsupported and must not be assumed equal. Inspect the language distributions rather than claiming universal support.',
        '- English dominates. Language association, small validation-topic groups and impurity-based importances limit causal conclusions.',
        '- This is the previously viewed Block 1 holdout, not a new independent test set. No topic hyperparameters are changed using these validation results or the leaderboard.',
        '- Improvement is not required by the assignment. A supported negative result is retained; the Kaggle model is not silently replaced.', '',
        'Explain: embeddings map texts to vectors; PCA compresses the training geometry; HDBSCAN finds dense regions and noise; K-means minimizes within-cluster squared distance for a chosen K; c-TF-IDF finds distinctive words after grouping documents. Then explain why train-only fitting and a common baseline matter.', '',
        'Sources: [BERTopic clustering](https://maartengr.github.io/BERTopic/getting_started/clustering/clustering.html), [embedding model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).']
    (out / 'RESULTS.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print(integration.to_string(index=False), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='artifacts/block2')
    build(parser.parse_args().out)
