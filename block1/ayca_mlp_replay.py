"""Replay Ayça's MLP + LaBSE on the shared split with the published feature caches."""

import argparse
import hashlib
import json
import platform
import zipfile
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from block1 import ayca_transfer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://www.kaggle.com/code/ayagrgl/group05-block1-mlp-histgb-labse?scriptVersionId=379906921"
OUT = ROOT / "block1/ayca_mlp_replay_results"
LABELS = ["entailment", "neutral", "contradiction"]
SUBMITTED = {"hidden_layer_sizes": (128,), "alpha": 0.0001}
GRID = {
    "hidden_layer_sizes": [(128,), (256,)],
    "alpha": [0.0001, 0.001, 0.01],
}
BASE_PARAMS = {
    "activation": "relu",
    "solver": "adam",
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 5,
    "max_iter": 60,
    "batch_size": 512,
    "learning_rate_init": 0.001,
    "random_state": 42,
}


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_inputs(*, record_submission=True):
    dataset = json.loads((ROOT / "block1/refinement_results/data_quality.json").read_text(encoding="utf-8"))
    for name, expected in dataset["source_sha256"].items():
        if ayca_transfer.sha(ROOT / "data" / name) != expected:
            raise ValueError(f"{name} differs from the official CSV used in the original forest run.")

    # These are checksums of the previously downloaded Kaggle version. Check them
    # before loading its caches, including the text index stored in the NPZ.
    provenance = json.loads((ROOT / "block1/ayca_transfer_results/plan.json").read_text(encoding="utf-8"))
    for name, expected in provenance["original_sha256"].items():
        if ayca_transfer.sha(ayca_transfer.INPUT / name) != expected:
            raise ValueError(f"{name} differs from the snapshot for Kaggle version 379906921")

    # The exact CSV from the original output archive is kept apart from our replay.
    with zipfile.ZipFile(ayca_transfer.INPUT / "kaggle_outputs.zip") as archive:
        published_csv = archive.read("submission.csv")
        if published_csv != archive.read("block1_outputs/submission.csv"):
            raise ValueError("The two submission files in the Kaggle archive differ.")
        for name in ("pos_cache.pkl", "labse_embeddings.npz", "split_manifest.csv"):
            cached = ayca_transfer.INPUT / "cache" / name
            if hashlib.sha256(archive.read("cache/" + name)).hexdigest() != ayca_transfer.sha(cached):
                raise ValueError(f"The extracted Kaggle cache differs from its original archive: {name}")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    published = pd.read_csv(BytesIO(published_csv))
    if list(published.columns) != ["id", "prediction"] or not published.id.equals(sample.id):
        raise ValueError("The archived submission does not align with the official test IDs.")
    if not published.prediction.isin([0, 1, 2]).all():
        raise ValueError("The archived submission contains an invalid class.")
    if record_submission:
        (ayca_transfer.INPUT / "kaggle_379906921_submission.csv").write_bytes(published_csv)
        save_json("published_submission.json", {
            "kaggle_version": 379906921,
            "official_test_rows": len(published),
            "csv_sha256": hashlib.sha256(published_csv).hexdigest(),
            "public_accuracy": 0.58113,
            "original_archive_sha256": provenance["original_sha256"]["kaggle_outputs.zip"],
            "source": SOURCE,
        })

    ns = ayca_transfer.source_namespace()
    data = pd.read_csv(ROOT / "data/train.csv")
    for role in ("premise", "hypothesis"):
        data[role + "_clean"] = data[role].map(ns["clean_text"])
    data["group"] = data.premise.map(ns["premise_group_key"])

    # Cleaning, word overlap, pretrained POS and frozen LaBSE are fixed mappings.
    # IDF, scaling and PCA are still learned separately on each training fold.
    numeric = ns["pair_features"](data)
    data[list(numeric)] = numeric
    ns.update(NUM_COLS=list(numeric), TEXT_COLS=["premise_clean", "hypothesis_clean"])
    cols = ns["TEXT_COLS"] + ["lang_abv"] + ns["NUM_COLS"]
    manifest = pd.read_csv(ROOT / "preprocessing/split_manifest.csv")
    cached = pd.read_csv(ayca_transfer.INPUT / "cache/split_manifest.csv")
    assert manifest.sort_values("id").reset_index(drop=True).equals(
        cached.sort_values("id").reset_index(drop=True))
    data = data.merge(manifest, on="id", how="left", validate="one_to_one")
    training = data[data.split.eq("train")].reset_index(drop=True)
    validation = data[data.split.eq("validation")].reset_index(drop=True)
    assert len(training) == 9667 and len(validation) == 2453
    assert set(training.group).isdisjoint(validation.group)
    return ns, cols, data, training, validation


def fit_features(ns, cols, training, validation):
    # When testing hidden widths and alpha, the feature matrix is identical for
    # every trial on one fold. Fit it once per fold and reuse those exact columns.
    transformer = ns["mlp_features"](True)
    train_matrix = transformer.fit_transform(training[cols]).astype(np.float32)
    validation_matrix = transformer.transform(validation[cols]).astype(np.float32)
    return transformer, train_matrix, validation_matrix


def evaluate(ns, cols, training, validation, name, params):
    start = perf_counter()
    transformer, train_matrix, val_matrix = fit_features(ns, cols, training, validation)
    feature_seconds = perf_counter() - start
    classifier = MLPClassifier(**BASE_PARAMS, **params)
    start = perf_counter()
    classifier.fit(train_matrix, training.label.to_numpy())
    fit_seconds = perf_counter() - start
    probabilities = classifier.predict_proba(val_matrix)
    predicted = classifier.classes_[probabilities.argmax(axis=1)]
    train_predictions = classifier.predict(train_matrix)
    result = {
        "source": SOURCE,
        "run": name,
        "settings": classifier.get_params(),
        "training_rows": len(training),
        "validation_rows": len(validation),
        "validation_accuracy": accuracy_score(validation.label, predicted),
        "validation_macro_f1": f1_score(validation.label, predicted, average="macro"),
        "training_accuracy_including_internal_stopping_rows": accuracy_score(training.label, train_predictions),
        "class_metrics": classification_report(validation.label, predicted, labels=[0, 1, 2],
                                               target_names=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(validation.label, predicted, labels=[0, 1, 2]).tolist(),
        "input_features": classifier.n_features_in_,
        "feature_blocks": {block: span.stop - span.start for block, span in transformer.output_indices_.items()},
        "weight_shapes": [list(w.shape) for w in classifier.coefs_],
        "bias_shapes": [list(b.shape) for b in classifier.intercepts_],
        "trainable_parameter_count": sum(array.size for array in classifier.coefs_ + classifier.intercepts_),
        "actual_epochs": classifier.n_iter_,
        "output_activation": classifier.out_activation_,
        "internal_stopping_accuracy_curve": classifier.validation_scores_,
        "training_loss_curve": classifier.loss_curve_,
        "feature_seconds": feature_seconds,
        "classifier_fit_seconds": fit_seconds,
        "local_platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
    predictions = validation[["id", "label", "language"]].assign(prediction=predicted)
    for index, label in enumerate(classifier.classes_):
        predictions[f"probability_{label}"] = probabilities[:, index]
    csv = f"{name}_validation_predictions.csv"
    predictions.to_csv(OUT / csv, index=False, lineterminator="\n")
    language_metrics = []
    for language, subset in predictions.groupby("language", sort=True):
        language_metrics.append({
            "language": language,
            "examples": len(subset),
            "accuracy": accuracy_score(subset.label, subset.prediction),
            "macro_f1": f1_score(subset.label, subset.prediction, labels=[0, 1, 2],
                                 average="macro", zero_division=0),
        })
    pd.DataFrame(language_metrics).to_csv(OUT / f"{name}_language_metrics.csv",
                                          index=False, lineterminator="\n")
    result["validation_predictions_sha256"] = ayca_transfer.sha(OUT / csv)
    save_json(f"{name}_metrics.json", result)
    print(f"{name}: accuracy {result['validation_accuracy']:.5f}, "
          f"macro F1 {result['validation_macro_f1']:.5f}, "
          f"{classifier.n_iter_} epochs, {classifier.n_features_in_} features, "
          f"{fit_seconds:.1f} s fit", flush=True)


def tune(ns, cols, training):
    # Reconstruct the grouped folds used in version 379906921. The ID manifest
    # below makes the exact folds in this replay inspectable.
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    folds = list(splitter.split(training, training.label, training.group))
    fold_ids = pd.concat([training.iloc[held][["id"]].assign(fold=fold)
                          for fold, (_, held) in enumerate(folds)])
    fold_ids.to_csv(OUT / "cv_fold_manifest.csv", index=False, lineterminator="\n")
    rows = []
    for fold, (fit, held) in enumerate(folds):
        a = training.iloc[fit]
        b = training.iloc[held]
        assert set(a.group).isdisjoint(b.group)
        start = perf_counter()
        _, a_matrix, b_matrix = fit_features(ns, cols, a, b)
        feature_seconds = perf_counter() - start
        for trial, params in enumerate(ParameterGrid(GRID)):
            model = MLPClassifier(**BASE_PARAMS, **params)
            start = perf_counter()
            model.fit(a_matrix, a.label.to_numpy())
            seconds = perf_counter() - start
            prediction = model.predict(b_matrix)
            rows.append({
                "fold": fold, "trial": trial, "width": params["hidden_layer_sizes"][0],
                "alpha": params["alpha"], "fit_rows": len(a), "fold_rows": len(b),
                "input_features": model.n_features_in_, "feature_seconds": feature_seconds,
                "actual_epochs": model.n_iter_, "classifier_fit_seconds": seconds,
                "accuracy": accuracy_score(b.label, prediction),
                "macro_f1": f1_score(b.label, prediction, average="macro"),
            })
            pd.DataFrame(rows).to_csv(OUT / "cv_fold_results.csv", index=False, lineterminator="\n")
            print(f"CV fold {fold}, trial {trial + 1}/6: {rows[-1]['accuracy']:.5f} "
                  f"in {seconds:.1f} s", flush=True)

    table = pd.DataFrame(rows).groupby(["trial", "width", "alpha"], as_index=False).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", lambda scores: scores.std(ddof=0)),
        mean_macro_f1=("macro_f1", "mean"),
        mean_classifier_fit_seconds=("classifier_fit_seconds", "mean"),
    ).sort_values(["mean_accuracy", "trial"], ascending=[False, True])
    table.to_csv(OUT / "cv_results.csv", index=False, lineterminator="\n")
    best = table.iloc[0]
    return {"hidden_layer_sizes": (int(best.width),), "alpha": float(best.alpha)}


def check_submission(ns, cols, data):
    # This reproduces the competition fit. The official test labels are
    # unavailable. Compare the output directly to the archived Kaggle decisions.
    samples = pd.read_csv(ROOT / "data/sample_submission.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    for role in ("premise", "hypothesis"):
        test[role + "_clean"] = test[role].map(ns["clean_text"])
    test[ns["NUM_COLS"]] = ns["pair_features"](test).reindex(
        columns=ns["NUM_COLS"], fill_value=0)

    start = perf_counter()
    _, training_matrix, test_matrix = fit_features(ns, cols, data, test)
    classifier = MLPClassifier(**BASE_PARAMS, **SUBMITTED)
    classifier.fit(training_matrix, data.label.to_numpy())
    predicted = pd.DataFrame({"id": test.id, "prediction": classifier.predict(test_matrix)})
    predictions = samples[["id"]].merge(predicted, on="id", how="left", validate="one_to_one")
    assert predictions.prediction.isin([0, 1, 2]).all()
    published = pd.read_csv(ayca_transfer.INPUT / "kaggle_379906921_submission.csv")
    matches = int(predictions.prediction.eq(published.prediction).sum())
    csv = predictions.to_csv(index=False, lineterminator="\n").encode()
    suffix = "" if platform.system() == "Windows" else f"_{platform.system().lower()}"
    recomputed = ayca_transfer.INPUT / f"recomputed_379906921_submission{suffix}.csv"
    recomputed.write_bytes(csv)
    save_json(f"submission_reproduction{suffix}.json", {
        "source": SOURCE, "rows_trained": len(data), "test_ids": len(samples),
        "matching_predictions": matches, "actual_epochs": classifier.n_iter_,
        "elapsed_seconds": perf_counter() - start,
        "recomputed_sha256": hashlib.sha256(csv).hexdigest(),
        "published_sha256": ayca_transfer.sha(ayca_transfer.INPUT / "kaggle_379906921_submission.csv"),
        "scikit_learn": sklearn.__version__, "python": platform.python_version(),
        "platform": platform.platform(),
    })
    print(f"Competition refit: {matches}/{len(samples)} predictions match the archived CSV", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "published-settings", "grid", "submission-check"), default="all")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    OUT.mkdir(exist_ok=True)
    ns, cols, data, training, validation = load_inputs()
    with threadpool_limits(limits=args.threads):
        if args.stage in ("all", "published-settings"):
            evaluate(ns, cols, training, validation, "published_settings", SUBMITTED)
        if args.stage in ("all", "grid"):
            chosen = tune(ns, cols, training)
            save_json("cv_selection.json", {
                "criterion": "Highest mean accuracy across the three training folds",
                "tie_breaker": "First grid candidate, matching GridSearchCV refit=accuracy",
                "settings": chosen,
                "published_settings": SUBMITTED,
            })
            if chosen != SUBMITTED or not (OUT / "published_settings_metrics.json").exists():
                evaluate(ns, cols, training, validation, "cv_selected", chosen)
        if args.stage in ("all", "submission-check"):
            check_submission(ns, cols, data)


if __name__ == "__main__":
    main()
