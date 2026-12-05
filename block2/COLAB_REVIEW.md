# Block 2 — completed Google Colab execution

Date: **5 December 2026**. [Saved Colab notebook](https://colab.research.google.com/drive/1U1ai8sob3pGhkzR7-OwqD_AkHWTf3VNp).
The executed notebook and compact outputs are also retained in this repository
for assessment without relying on access to a private Drive account.

All six code cells completed without error. The run freshly computed frozen
embeddings for all 12,120 pairs, fitted train-only PCA and both topic models,
then trained the three classifier arms. The original source revision is
`3540abd03ffc361fb17e5c9bc4fd1de35277777b`; model settings and seeds were unchanged.
Colab setup required `virtualenv` because `ensurepip` was unavailable. The
official CSVs were uploaded through the Files panel, copied into `data/`, and
checked against the original source hashes and split IDs.

## Actual Colab metrics

| Arm | Accuracy | Macro-F1 | Macro-AUROC |
| --- | ---: | ---: | ---: |
| Original 240-tree Forest | 0.546678 | 0.541815 | 0.734058 |
| + HDBSCAN topic categories | 0.545047 | 0.540434 | 0.732636 |
| + K-means topic categories | 0.543009 | 0.538347 | 0.735571 |

Neither topic extension improves accuracy or macro-F1. The slight K-means AUROC
increase measures score ranking, not the final highest-probability class. These
are validation results, not new Kaggle scores; the Block 1 submission is retained.

`colab_results/independent_verification.json` records a second local recomputation
of accuracy, F1, each class AUROC, macro-AUROC, matrices, probabilities and topic
counts from the exported cloud files. The unchanged baseline prediction hash
matches Block 1 exactly. The archive's SHA-256 was compared with the value
printed in Colab before extraction. No local predictions were used as cloud inputs.

## Topic interpretation with cloud counts

The main themes and limits of the local discussion remain recognizable, but its
exact counts must not be substituted for cloud counts. NLI counts below are
**entailment / neutral / contradiction** and are descriptive only.

| Model / topic | Training n | NLI counts | Actual words and interpretation |
| --- | ---: | --- | --- |
| HDBSCAN 0 | 1,304 | 492 / 359 / 453 | `ya`, `na`, `i`, `wa`, `kwa`, `you`: a mixed language/conversational grouping, not a narrow semantic theme; 706 English and 231 Swahili pairs |
| HDBSCAN 1 | 74 | 31 / 28 / 15 | `church`, `tower`, `eglise`, `coast`: tentatively historic buildings/places; 51 English pairs |
| HDBSCAN 2 | 61 | 18 / 21 / 22 | `saving`, `personal`, `investment`, `net`, `gdp`: saving and investment; 42 English pairs |
| K-means 3 | 686 | 231 / 230 / 225 | `information`, `management`, `agencies`, `federal`: institutional administration and rules; 477 English pairs |
| K-means 7 | 492 | 172 / 165 / 155 | `saving`, `cost`, `tax`, `increase`, `postal`: economic costs and finance; 333 English pairs |
| K-means 12 | 392 | 142 / 124 / 126 | `temple`, `church`, `built`, `museum`, `tower`: historic/religious sites and landmarks; 262 English pairs |

Actual documents and the three largest topics for each method are retained in
`topic_inspection.json`, `*_representative_documents.json` and the notebook.
All three NLI labels occur in these themes; topics do not encode the inference
classes. The local discussion supplies concrete example IDs for the recognizable
themes, while cloud assignment files establish membership for this execution.

HDBSCAN leaves **8,228 training pairs** and **2,147 validation pairs** as noise.
Its three non-outlier topics cover only a minority of the corpus. K-means topic
19 still contains 248 Swahili pairs out of 282, despite Swahili representing
only 307 of 9,667 training pairs overall. This is a strong local language effect
even though aggregate language NMI is small. Swahili is not in the encoder's
documented language list, and Chinese/Thai word tokenization is limited.

## Error analysis with sample counts

- HDBSCAN topic 1: 26 validation pairs; errors fall from 11 to 8. This small
  subset does not support a strong generalization claim.
- K-means topic 3: 153 validation pairs; both arms make 55 errors. Shared
  institutional content does not resolve every logical relationship.
- K-means topic 7: 161 validation pairs; errors rise from 78 to 82. In topic 12,
  both arms make 44 errors among 109 pairs.
- The language-dominated K-means topic 19 has 73 validation pairs; errors change
  from 37 to 35, still too little evidence to claim improved Swahili reasoning.

The complete error tables, actual pairs, predicted classes and continuous
probabilities are retained. The overall negative result matters more than
selecting a few favorable topic-level changes.

## Reproducibility limits

With the same declared settings, the Colab and Windows runs differ on one
HDBSCAN training assignment and 70 K-means training assignments; K-means also
differs on 22 validation assignments. Final validation predictions differ on
13 rows for the HDBSCAN extension and 108 for K-means. The original Forest
predictions have **zero differences**. These measurements are retained in the
independent verification JSON.

Fixed seeds do not promise bitwise equivalence across platforms; see the
[PyTorch reproducibility documentation](https://docs.pytorch.org/docs/2.15/notes/randomness.html).
Numerical differences in frozen encoding/reduction and clustering can propagate
to the Forest when topic features change. This is a plausible explanation,
not an isolated causal diagnosis. We retain both runs rather than forcing
agreement or selecting the better platform score.

Fresh Colab embedding extraction took 671.59 seconds and recorded 36 truncated
pairs at the 128-token limit. The cloud environment is Python 3.13.18 with the
same pinned core package versions; exact details are in `environment.json`.
Private Google user identifiers and stale imported local execution timestamps
were removed from the repository notebook metadata; code, outputs and execution
counts were preserved. `colab_execution_evidence.json` records both download and
retained-notebook hashes.
