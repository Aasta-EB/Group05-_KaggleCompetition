# Interpretation of the local CPU topics

This document records the original Windows CPU run. The separate Colab run is
documented in `COLAB_REVIEW.md` and `colab_results/`; some topic counts and
extended-model metrics differ slightly. The baseline predictions match exactly.

These names are our interpretations of actual words and documents, not ground
truth topic labels. Topic IDs are arbitrary and are not comparable numerically
between algorithms. Counts below refer to training pairs. NLI class counts are
shown as **entailment / neutral / contradiction** and are used only after fitting.

## HDBSCAN: all three non-outlier topics

HDBSCAN identifies only 1,438 of 9,667 unique training pairs as non-outliers:
**8,229 (85.12%) are noise**. Validation has an even larger noise fraction,
87.53%. This setting finds small dense regions rather than an exhaustive
thematic partition. PCA retains 61.87% of the original embedding variance;
its 50-dimensional geometry and the fixed density thresholds may contribute
to the high noise fraction. We did not change settings to improve holdout scores.

| Topic | Training n | NLI counts | Interpretation and evidence |
| --- | ---: | --- | --- |
| 0 | 1,304 | 492 / 359 / 453 | Mixed conversational/language cluster, not a clean semantic topic. Top words include `ya`, `na`, `wa`, `kwa`, `i`, `you`, `he`, `not`. English accounts for 706 rows and Swahili for 231. Example `0a3f52c547` discusses policy wonking; `a7b0b9498c` says “It's just the beginning!” These unrelated contents argue against inventing a narrow topic name. |
| 1 | 73 | 30 / 28 / 15 | Tentatively historic buildings and places. Words include `church`, `tower`, `eglise`, `coast`. Example `dd883e1f46` concerns the Temple of Athena and remains of a library; `aadf35db6b` describes Martello towers constructed against invasion. There are 50 English rows, but other languages also occur. The small group and words such as `beach` make this a broad, imperfect theme. |
| 2 | 61 | 18 / 21 / 22 | Saving, investment and economics. Words include `saving`, `personal`, `investment`, `net`, `national`, `gdp`, `assets`. Example `947c1b6778` discusses domestic saving and net foreign investment; `894547d4d9` discusses taxes. There are 42 English rows. All three NLI labels occur, illustrating that shared subject matter does not determine the inference relationship. |

Noise is an output category, not an additional coherent topic. Its large size
limits both the coverage of the topic analysis and how informative its one-hot
feature can be for classification.

## K-means: three interpretable themes, plus a language counterexample

K-means assigns every training pair to one of 20 clusters. Having no outliers is
a property of this algorithm, not evidence that every document is well matched.
The three largest clusters are dominated by pronouns and conversation markers;
they look partly like speaking style. We also inspect the following content
clusters to avoid interpreting only the most frequent words in the whole corpus.

| Topic | Training n | NLI counts | Interpretation and evidence |
| --- | ---: | --- | --- |
| 3 | 683 | 229 / 230 / 224 | Institutional administration and rules. Words include `information`, `management`, `agencies`, `federal`, `act`, `agency`. Example `5130fd2cb5` concerns comments used to formulate interim rules; `5b72532a0b` concerns law-firm practice groups. There are 475 English rows. The nearly balanced class counts show a content grouping, not a neutral/entailment/contradiction classifier. |
| 7 | 492 | 172 / 165 / 155 | Economic costs and finance. Words include `saving`, `cost`, `tax`, `increase`, `costs`, `postal`. Example `7e89da4ba3` discusses uncertainty about how nontransportation costs vary with distance. This is broader than HDBSCAN topic 2: it includes costs, taxation and saving, rather than only a dense investment-related core. English accounts for 333 rows. |
| 12 | 392 | 142 / 124 / 126 | Historic/religious sites and built landmarks. Words include `temple`, `church`, `built`, `museum`, `gardens`, `tower`. Example `cad235551c` describes vendors selling shrine offerings. This supports a broad places/heritage interpretation, but not a claim that every row is about a church. English accounts for 262 rows. |

**Language counterexample — topic 19:** 248 of its 282 pairs are Swahili
(87.94%), although Swahili is only 307 of 9,667 training pairs (3.18%). It
contains 80.78% of all training Swahili pairs. Its top words (`ya`, `na`, `wa`,
`kwa`, `katika`, `za`, `ni`) are consistent with a language grouping rather than
one narrow subject. The remaining rows include Urdu, Hindi and a few other
languages. The model's documented training-language list does not include
Swahili, so this is a substantial limitation, not evidence of universal
multilingual semantic alignment.

Language NMI is 0.0314 for HDBSCAN and 0.0595 for K-means on unique training
documents. These aggregate values do not erase local language-dominated
clusters; HDBSCAN's large shared noise category can also dilute associations.
Use the per-topic language counts and examples alongside NMI.

## Connection to classification and errors

| Arm | Accuracy | Macro-F1 | Macro-AUROC | Correct / 2,453 |
| --- | ---: | ---: | ---: | ---: |
| Original Forest | 0.546678 | 0.541815 | 0.734058 | 1,341 |
| Forest + HDBSCAN topics | 0.545862 | 0.541404 | 0.732299 | 1,339 |
| Forest + K-means topics | 0.543009 | 0.537632 | 0.735091 | 1,332 |

The baseline exactly reproduces Block 1 validation predictions. HDBSCAN fixes
50 baseline errors but introduces 52 new errors; K-means fixes 43 and introduces
52. Their net accuracy changes are -0.0815 and -0.3669 percentage points. Neither
extension improves accuracy or macro-F1 in this controlled experiment.

K-means increases macro-AUROC by only 0.00103 while accuracy decreases. AUROC
evaluates one-vs-rest ranking across thresholds; accuracy evaluates the highest
probability class for each row. Ranking can improve slightly without improving
the final three-way choice. This small difference is not a significance claim.

### Actual validation disagreements

- **HDBSCAN topic 1, `71c14d61a6`:** the premise refers to first signs of
  pre-Roman Etruscans; the hypothesis calls them the most accurate accounts.
  Accuracy of the accounts is added information. The recorded gold class is
  neutral; the baseline predicts entailment and the extension predicts neutral.
  Topic 1 has only 26 validation pairs: errors fall from 11 to 8, which is too
  small a group for a strong generalization claim.
- **K-means topic 3, `fbd26839bc`:** the premise says services may be more
  effective in the emergency department; the hypothesis uses “ED” for that
  setting. Gold entailment is corrected from baseline neutral to entailment.
  This does not prove that the topic feature learned the abbreviation: the
  Forest's feature-sampling pool changes when columns are appended. Across
  all 154 validation pairs in this topic, errors fall from 56 to 53.
- **K-means topic 7, `0989d728ff`:** premise “Total volume grew 13.” versus
  hypothesis “Overall volume decreased.” Gold contradiction was predicted
  correctly by the baseline but becomes entailment with topics. Shared
  financial content does not resolve opposing growth directions. Across all
  160 validation pairs in this topic, errors rise from 77 to 78.

HDBSCAN's noise group contains 2,147 validation pairs and 987 extended-model
errors, compared with 979 baseline errors. K-means' language-dominated topic 19
has 73 validation pairs; both arms make 37 errors. These counts illustrate why
coverage and language limitations matter beyond a single overall accuracy.

The original Forest therefore remains the documented Block 1 competition
model. These are local validation results, not new Kaggle scores. The Block 2
negative result is retained rather than retuning on the reported holdout.

The topic/class tables contain all three labels in the themes above. Content
alone cannot determine entailment: a hypothesis can preserve, add to or negate
information while staying within the same topic.

`results/integration_results.csv` compares the original Forest with each topic
extension. `*_validation_errors_by_topic.csv` reports baseline and extended
error counts, rates and group sizes on the identical validation rows. The
corresponding `*_validation_topic_predictions.csv` retains actual pairs and
continuous probabilities, so disagreements can be inspected directly.

Do not infer a reliable improvement within a small topic from a handful of
changed predictions. Topic features only encode broad membership; they cannot
reliably resolve negation scope, quantifiers or unsupported details. A negative
or negligible integration result is valid and must be retained.
