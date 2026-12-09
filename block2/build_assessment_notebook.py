"""Pair the preserved Colab run with a walkthrough for the assessment."""

import csv
from pathlib import Path
from textwrap import dedent

import nbformat


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / '05_BERTopic_Block2_Colab_Executed.ipynb'
TARGET = ROOT / '06_BERTopic_Block2_Assessment.ipynb'
RESULTS = ROOT / 'colab_results'


def build():
    archived = nbformat.read(SOURCE, as_version=4)
    training_cells = [cell for cell in archived.cells if cell.cell_type == 'code']
    if len(training_cells) != 6 or any(cell.execution_count is None for cell in training_cells):
        raise ValueError('The source must contain all six executed Colab cells.')

    def markdown(text):
        return nbformat.v4.new_markdown_cell(dedent(text).strip())

    with (RESULTS / 'integration_results.csv').open(encoding='utf-8', newline='') as file:
        results = list(csv.DictReader(file))
    labels = ['Original Random Forest', 'Random Forest with HDBSCAN topics', 'Random Forest with K-means topics']
    table = [
        '| Validation model | Accuracy | Macro-F1 | Macro-AUROC |',
        '| --- | ---: | ---: | ---: |',
    ]
    for label, row in zip(labels, results, strict=True):
        table.append(
            f"| {label} | {float(row['accuracy']):.4%} | "
            f"{float(row['macro_f1']):.4%} | {float(row['macro_auroc']):.6f} |"
        )

    nb = nbformat.v4.new_notebook(metadata=archived.metadata)
    nb.cells = [
        markdown("""
        # Block 2 · Do topics help our Random Forest compare two sentences?

        Group05! · Machine Learning Techniques · UCLM

        In Block 1 we taught a classifier to decide whether a hypothesis follows from a
        premise, adds unsupported information, or contradicts it. Here we ask a different
        question. If the classifier also knows the sentences are about finance, historical
        buildings or another topic, does it make better decisions?

        We keep the original Random Forest and its Block 1 features as our reference.
        We try two ways of finding topics with BERTopic and give each set of topic groups
        to a separate copy of the same classifier.
        """),
        markdown(
            '\n'.join(table)
            + '\n\nBoth topic versions made fewer correct decisions than the original forest. '
            'K-means slightly improved how the model ranks cases by class probability.'
            '\n\nThese are the saved results from the 5 December Colab run. You can read the '
            'tables and plots below as they are. This copy keeps the six original code cells '
            'and outputs together with an explanation of what each cell does.'
            '\n\n[Project repository](https://github.com/Aasta-EB/Group05-_KaggleCompetition/tree/Hamdi-Branch) · '
            '[Official competition data](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)'
        ),
        markdown("""
        ## Load the official data and check the split

        Use a fresh Colab runtime and upload the official competition ZIP or its three CSV
        files if requested. The first cell checks out the source revision used for the run,
        installs the pinned packages in an isolated Python environment and verifies the
        input files. This is how we give everyone the same data and code to start from.
        The stored outputs include package versions, settings and seed 42. CPU was sufficient.
        The first run downloads the public embedding weights.

        We reuse 9,667 training pairs and 2,453 validation pairs across all 15 languages.
        Identical normalized premises stay together so an exact repeat cannot appear on
        both sides. Closely related sentences or translations can still cross that boundary.
        """),
        training_cells[0],
        markdown("""
        ## Turn each pair into one document

        Each document reads `Premise: ... / Hypothesis: ...` so we can inspect both roles
        together. We use both sentences because either can reveal a subject that is unclear
        on its own. If an exact training pair repeats, we fit its topic once and map the result
        back to its rows. In this run all 9,667 training pairs were unique. A repeated premise
        with a different hypothesis remains a separate document.

        Here is the class balance. The labels are available for analysis, and the topic
        models learn from the text without using those labels.

        | Partition | Entailment | Neutral | Contradiction |
        | --- | ---: | ---: | ---: |
        | Training | 3,320 | 3,101 | 3,246 |
        | Validation | 856 | 779 | 818 |

        The next cell uses the same pretrained multilingual MiniLM encoder for every pair.
        An embedding is a list of 384 numbers the model uses to represent a text. We use
        existing model weights and train no new encoder. The sequence limit was 128 tokens
        and 36 pairs reached the truncation check in the saved run. The model's published
        language list does not include Swahili. Its earlier training may include NLI data or
        overlap with competition text. We did not add external labels or answers.
        """),
        training_cells[1],
        markdown("""
        ## Give the two clustering methods the same input

        PCA projects the 384 coordinates down to 50. It learns that projection from training
        embeddings, then applies it to validation. The retained components account for about
        61.87% of the training variance. Both methods get these same coordinates. We fixed
        their settings before reading validation scores.

        - **HDBSCAN** looks for groups in dense regions and can leave an example unassigned.
          With minimum cluster size 45 and minimum samples 10 it found three groups and
          marked 8,228 training pairs as noise, about 85%. This gives us a few dense groups
          and limited coverage of the dataset.
        - **K-means** starts with 20 centers, assigns examples to their nearest center and
          updates the centers from their assigned examples. It uses ten starting sets of
          centers and returns 20 groups. Every pair gets a group because this method
          partitions the whole input at the chosen resolution.

        After grouping, BERTopic combines the training texts from each cluster and uses
        **c-TF-IDF** to find words that are common in that cluster and distinctive across
        clusters. The topic words help us read the groups. We use the same word extraction
        settings for both methods. A short English stop list filters the topic word display.
        Simple tokenization has limits for scripts such as Chinese and Thai.
        """),
        training_cells[2],
        markdown("""
        ## Train the original forest and then add topics

        The first arm sees the same 2,557 inputs as our Block 1 forest. That includes text
        n-grams, word overlap and other pair cues, plus part-of-speech features. This arm
        reproduces all 2,453 Block 1 validation predictions.

        In each of the other arms we add yes/no columns for topic membership, using
        categories learned on training. HDBSCAN's noise group has its own column. For K-means,
        topic 19 is the name of a group. Its number carries no meaning about the topic's
        distance or importance. We fit new copies of the 240-tree forest with the same
        parameters and seed and score all three arms on the same validation pairs.

        Accuracy counts correct labels. Macro-F1 gives the three classes equal weight.
        In each confusion matrix the rows show the true labels and the columns show the
        predicted labels. Each ROC curve uses the model's scores for one class against
        the other two. Macro-AUROC averages the three areas. In this run all classes were
        available for scoring.

        Adding columns also changes the pool of features that a forest samples at each
        split when `max_features='sqrt'`. These experiments measure the practical effect
        of feeding the forest topic membership under the same settings. The changes in
        individual predictions cannot identify which topic cue caused a decision.
        """),
        training_cells[3],
        markdown("""
        ## Inspect the groups using words, examples and counts

        First use the size chart to check coverage. Then compare label counts and language
        counts with the displayed documents. An interesting cluster can collect examples
        from one language or writing style even when its texts cover several subjects.

        | Colab cluster | Training pairs | What we see in the texts |
        | --- | ---: | --- |
        | HDBSCAN 0 | 1,304 | A broad mixed group. Examples include policy discussion and the start of a journey. It contains 706 English and 231 Swahili pairs. |
        | HDBSCAN 1 | 74 | A small group about historic buildings and places. Terms such as `church` and `tower`, alongside passages about old towers and historical sites, support this reading. |
        | HDBSCAN 2 | 61 | Saving and investment. The words `investment` and `gdp` and examples about domestic saving support that description. It has 18 entailments, 21 neutral pairs and 22 contradictions. |
        | K-means 3 | 686 | Public administration and institutions. Words include `information`, `management` and `federal`. The three NLI labels occur in nearly equal numbers. |
        | K-means 7 | 492 | Finance and costs. Terms include `saving`, `cost` and `tax`, with examples about costs and other economic decisions. |
        | K-means 12 | 392 | Religious sites and landmarks. Terms include `temple`, `church`, `museum` and `tower`. |

        K-means topic 19 contains 248 Swahili pairs out of 282, while there are only 307
        Swahili pairs in the full training split. This concentration is a reason to consider
        language as part of the cluster's structure. The dataset itself is uneven by
        language. For example, 1,399 validation pairs are English and 78 are Swahili.

        The saved plots and tables below come from Colab. The cell also contains a labelled
        appendix from the earlier Windows run, whose counts and some predictions differ.
        Use the Colab counts in this walkthrough when discussing the primary result.
        """),
        training_cells[4],
        markdown("""
        ## Read the mistakes at the sentence level

        The HDBSCAN arm corrected 50 baseline errors and added 54, for four fewer correct
        decisions overall. K-means corrected 45 and added 54, for nine fewer. In HDBSCAN
        topic 1, errors fell from 11 to 8, but the topic has just 26 validation examples.
        In K-means topic 7, errors rose from 78 to 82 across 161 examples.

        - **HDBSCAN topic 1, pair `71c14d61a6`.** The premise mentions early signs of the
          pre-Roman Etruscans. The hypothesis says the accounts are the most accurate,
          which requires an extra fact. The baseline predicts entailment. The HDBSCAN
          arm changes the answer to neutral, which matches the recorded label.
        - **K-means topic 12, pair `dd0c75f612`.** The premise lists two photography shops
          that stock specialist film. The hypothesis claims that one shop has a greater
          variety. The list supplies no comparison, so the recorded label is neutral.
          The baseline predicts entailment and the K-means arm correctly predicts neutral.
        - **K-means topic 12, pair `a4e7a8087a`.** The premise calls Kom Ombo an unusual
          temple devoted to two gods. The hypothesis calls it standard in every way.
          That conflicts with the original description. The baseline correctly predicts
          contradiction, while the K-means arm predicts neutral.

        The last two pairs are in the same K-means topic, and the model changed their
        predictions in opposite directions of correctness. A group can give the model
        some context while leaving the scope, wording and logic of the hypothesis to
        the other features.
        """),
        markdown("""
        ## What do we keep for the oral defense?

        This Colab experiment supports keeping the original forest as our reference
        within Block 2. Its validation accuracy and macro-F1 were higher than both
        topic arms. The K-means macro-AUROC gain of about 0.0015 shows a small change
        in probability ranking, and its final class choices were less accurate.
        These arms were compared on the saved local validation examples. The team
        decides its submitted Block 1 competition entry separately.

        If we revisit topic features, we would plan the next experiment on training data.
        The most direct questions are whether the HDBSCAN coverage improves with different
        density settings, and whether topic words and grouping improve with better
        documented language support. Keep the same evaluation protocol and record the
        full results, including unfavorable changes.

        The final cell prints the environment and verification and shows how to export the
        evidence. The `colab_results/` files also include the per-class AUROC, exact
        validation predictions, topic counts and audited topic assignments. We retain
        the original executed notebook alongside this assessment copy.
        """),
        training_cells[5],
    ]
    nbformat.validate(nb)
    nbformat.write(nb, TARGET)
    print(TARGET.relative_to(ROOT.parent))


if __name__ == '__main__':
    build()
