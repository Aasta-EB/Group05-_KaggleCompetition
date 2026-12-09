"""Compare an MLP with RF240 while keeping Hamdi's input features fixed."""

import argparse
import json
import platform
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from block1.experiment import LABELS, load_data, plt, sha, write_json
from block1.features import SEED, PairFeatures, ensure_pos_resources

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "preprocessing/split_manifest.csv"
FOLD_FILE = ROOT / "block1/results/cv_fold_manifest.csv"
RF_RESULTS = ROOT / "block1/refinement_results"
ESTIMATOR_SETTINGS = {
    "activation": "relu",
    "solver": "adam",
    "learning_rate_init": 0.001,
    "batch_size": 512,
    "early_stopping": False,
    "shuffle": True,
}
WIDTHS = (128, 256)
ALPHAS = (0.0001, 0.01)
EPOCHS = (12, 24, 36)
CLASSES = [0, 1, 2]


def build_features(train, held_out):
    # These are precisely the original forest's feature definitions. I fit the
    # TF-IDF vocabularies, chi-square selector, and language encoder afresh.
    # The frozen English/Russian POS taggers are reused by PairFeatures.
    features = PairFeatures(mode="selected", include_pos=True)
    train_matrix = features.fit_transform(train, train.label)
    held_out_matrix = features.transform(held_out)
    for matrix in (train_matrix, held_out_matrix):
        assert matrix.shape[1] == len(features.get_feature_names_out()) == 2557
        assert np.isfinite(matrix.data).all()
    return features, train_matrix, held_out_matrix


def make_model(width, alpha):
    # Reuse a seeded RNG object so its state advances across partial_fit calls.
    # Adam also retains its optimizer state as each new epoch continues the fit.
    return MLPClassifier(
        hidden_layer_sizes=(width,),
        alpha=alpha,
        random_state=np.random.RandomState(SEED),
        **ESTIMATOR_SETTINGS,
    )


def score(y, predictions):
    return {
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(y, predictions, labels=CLASSES, average="macro", zero_division=0),
    }


def search(train, folds, out):
    """Choose width, regularization and epoch count without using validation."""
    rows = []
    feature_times = []
    for fold in sorted(folds.unique()):
        held = train.id.map(folds).eq(fold)
        fit, check = train.loc[~held], train.loc[held]
        assert set(fit.premise_group).isdisjoint(check.premise_group)
        started = perf_counter()
        _, fit_matrix, check_matrix = build_features(fit, check)
        feature_times.append({
            "fold": fold, "fit_rows": len(fit), "held_rows": len(check),
            "feature_seconds": perf_counter() - started,
        })
        for width, alpha in product(WIDTHS, ALPHAS):
            model = make_model(width, alpha)
            fit_seconds = 0.0
            for epoch in range(1, max(EPOCHS) + 1):
                started = perf_counter()
                model.partial_fit(fit_matrix, fit.label, classes=CLASSES)
                fit_seconds += perf_counter() - started
                if epoch in EPOCHS:
                    predictions = model.predict(check_matrix)
                    rows.append({
                        "fold": fold, "hidden_units": width, "alpha": alpha, "epochs": epoch,
                        **score(check.label, predictions),
                        "train_accuracy": model.score(fit_matrix, fit.label),
                        "fit_seconds": fit_seconds,
                    })
            pd.DataFrame(rows).to_csv(out / "cv_folds.csv", index=False)
            print(f"Fold {fold}: {width} hidden units, alpha={alpha:g}, {fit_seconds:.1f} s", flush=True)

    pd.DataFrame(feature_times).to_csv(out / "cv_feature_times.csv", index=False)
    ranking = (
        pd.DataFrame(rows)
        .groupby(["hidden_units", "alpha", "epochs"], as_index=False)
        .agg(cv_accuracy=("accuracy", "mean"), cv_accuracy_std=("accuracy", "std"),
             cv_macro_f1=("macro_f1", "mean"), train_accuracy=("train_accuracy", "mean"),
             fit_seconds=("fit_seconds", "sum"), folds=("fold", "count"))
        .sort_values(["cv_accuracy", "cv_macro_f1", "hidden_units", "epochs", "alpha"],
                     ascending=[False, False, True, True, False])
    )
    assert len(ranking) == len(WIDTHS) * len(ALPHAS) * len(EPOCHS)
    assert ranking.folds.eq(3).all()
    ranking.to_csv(out / "cv_results.csv", index=False)
    selection = ranking.iloc[0].to_dict()
    write_json(out / "selection.json", selection)
    return selection


def train_selected(matrix, labels, selected):
    model = make_model(int(selected["hidden_units"]), selected["alpha"])
    # Epoch count is chosen by grouped CV. Refit for that exact count on all
    # saved training examples, with no random row split inside the estimator.
    for _ in range(int(selected["epochs"])):
        model.partial_fit(matrix, labels, classes=CLASSES)
    assert model.t_ == len(labels) * int(selected["epochs"])
    return model


def evaluate(train, validation, selected, out):
    started = perf_counter()
    features, train_matrix, validation_matrix = build_features(train, validation)
    feature_seconds = perf_counter() - started
    started = perf_counter()
    model = train_selected(train_matrix, train.label, selected)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    probabilities = model.predict_proba(validation_matrix)
    predictions = model.classes_[probabilities.argmax(axis=1)]
    predict_seconds = perf_counter() - started
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)

    results = validation[["id", "language", "label"]].copy()
    results["prediction"] = predictions
    for label, name in enumerate(LABELS):
        results[f"prob_{name}"] = probabilities[:, label]
    results.to_csv(out / "validation_predictions.csv", index=False)
    report = classification_report(
        validation.label, predictions, labels=CLASSES, target_names=LABELS,
        output_dict=True, zero_division=0,
    )
    write_json(out / "classification_report.json", report)
    counts = confusion_matrix(validation.label, predictions, labels=CLASSES)
    pd.DataFrame(counts, index=LABELS, columns=LABELS).to_csv(
        out / "confusion_matrix.csv", index_label="true_class"
    )
    pd.DataFrame([
        {"language": language, "count": len(group), **score(group.label, group.prediction)}
        for language, group in results.groupby("language")
    ]).to_csv(out / "language_metrics.csv", index=False)

    forest = pd.read_csv(RF_RESULTS / "RandomForest_legacy_selected2500_1_predictions.csv")
    assert set(forest.id) == set(results.id)
    paired = forest[["id", "label", "prediction"]].merge(
        results, on=["id", "label"], suffixes=("_rf", "_mlp"), validate="one_to_one"
    )
    assert len(paired) == len(validation)
    paired.to_csv(out / "paired_rf_mlp_predictions.csv", index=False)
    rf_correct = paired.prediction_rf.eq(paired.label)
    mlp_correct = paired.prediction_mlp.eq(paired.label)

    metrics = {
        "validation": score(validation.label, predictions),
        "rf_validation": score(paired.label, paired.prediction_rf),
        "train": score(train.label, model.predict(train_matrix)),
        "rf_only_correct": int((rf_correct & ~mlp_correct).sum()),
        "mlp_only_correct": int((mlp_correct & ~rf_correct).sum()),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "feature_seconds": feature_seconds,
        "mlp_fit_seconds": fit_seconds,
        "mlp_predict_seconds": predict_seconds,
        "input_features": model.n_features_in_,
        "tfidf_columns_before_selection": int(features.reducer_.n_features_in_),
        "tfidf_columns_retained": int(features.reducer_.get_support().sum()),
        "input_feature_counts": {"pair": 20, "pos": 22, "language": 15},
        "hidden_layers": list(model.hidden_layer_sizes),
        "seed": SEED,
        "weight_shapes": [list(weights.shape) for weights in model.coefs_],
        "bias_shapes": [list(bias.shape) for bias in model.intercepts_],
        "trainable_parameter_count": int(sum(p.size for p in model.coefs_ + model.intercepts_)),
        "output_activation": model.out_activation_,
        "epochs_run": len(model.loss_curve_),
        "classes": model.classes_.tolist(),
    }
    pd.DataFrame({"epoch": range(1, len(model.loss_curve_) + 1), "loss": model.loss_curve_}).to_csv(
        out / "training_loss.csv", index=False
    )
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def save_figures(out):
    counts = pd.read_csv(out / "confusion_matrix.csv", index_col="true_class")
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(counts.to_numpy(), display_labels=LABELS).plot(
        ax=axis, colorbar=False, cmap="Blues", values_format="d"
    )
    axis.set_title("MLP on the shared validation set")
    figure.tight_layout()
    figure.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    chosen = json.loads((out / "selection.json").read_text())
    checkpoints = pd.read_csv(out / "cv_results.csv")
    checkpoints = checkpoints.loc[
        checkpoints.hidden_units.eq(chosen["hidden_units"]) & checkpoints.alpha.eq(chosen["alpha"])
    ].sort_values("epochs")
    figure, axis = plt.subplots(figsize=(6.3, 4))
    axis.plot(checkpoints.epochs, checkpoints.train_accuracy, "o-", label="Training folds")
    axis.plot(checkpoints.epochs, checkpoints.cv_accuracy, "s-", label="Held folds")
    axis.set(
        title="Grouped CV checkpoints for the chosen width and alpha",
        xlabel="Epochs",
        ylabel="Mean accuracy across 3 folds",
        xticks=checkpoints.epochs,
        ylim=(0, 1),
    )
    axis.axvline(chosen["epochs"], color="0.5", linestyle="--", label="Selected epoch budget")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "cv_checkpoints.png", dpi=150)
    plt.close(figure)


def run(data_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    data_hashes = json.loads((RF_RESULTS / "deployment_selection.json").read_text())["source_sha256"]
    assert all(sha(data_dir / filename) == digest for filename, digest in data_hashes.items())
    labeled, _, _ = load_data(data_dir)
    manifest = pd.read_csv(SPLIT_FILE).set_index("id").split
    assert manifest.index.is_unique and set(manifest.index) == set(labeled.id)
    train = labeled.loc[labeled.id.map(manifest).eq("train")].reset_index(drop=True)
    validation = labeled.loc[labeled.id.map(manifest).eq("validation")].reset_index(drop=True)
    assert (len(train), len(validation)) == (9667, 2453)
    assert set(train.premise_group).isdisjoint(validation.premise_group)
    folds = pd.read_csv(FOLD_FILE).set_index("id").fold
    assert folds.index.is_unique and set(folds.index) == set(train.id)
    assert set(folds) == {0, 1, 2}

    import nltk
    import scipy
    import sklearn

    write_json(out / "plan.json", {
        "seed": SEED,
        "features": "Original RF240 PairFeatures selected, include_pos=True. No extra MLP scaling.",
        "split_sha256": sha(SPLIT_FILE),
        "fold_sha256": sha(FOLD_FILE),
        "data_sha256": data_hashes,
        "package_versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "nltk": nltk.__version__,
        },
        "mlp_settings": ESTIMATOR_SETTINGS,
        "widths": WIDTHS, "alphas": ALPHAS, "epochs": EPOCHS,
        "selection": "Mean grouped-CV accuracy, then macro-F1, lower width, fewer epochs, higher alpha.",
        "validation_note": "The shared validation set was previously used for reporting. No validation or Kaggle score selects a setting in this run.",
    })
    ensure_pos_resources()
    with threadpool_limits(limits=2):
        selected = search(train, folds, out)
        print(f"Frozen CV selection: {selected}", flush=True)
        evaluate(train, validation, selected, out)
    save_figures(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "block1/hamdi_feature_mlp_results")
    args = parser.parse_args()
    run(args.data_dir, args.out)


if __name__ == "__main__":
    main()
