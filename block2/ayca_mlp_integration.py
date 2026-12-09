"""Fit the published Block 1 MLP with and without BERTopic membership."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from block1 import ayca_mlp_replay as replay


ARMS = ("baseline", "HDBSCAN", "KMeans")
LABELS = ("entailment", "neutral", "contradiction")


def align_assignments(path, train, validation):
    if path.is_dir():
        partitions = []
        for split in ("train", "validation"):
            streams = [
                pd.read_csv(path / f"{arm}_{split}_assignments.csv", usecols=["id", "topic"])
                .set_index("id").topic.rename(arm)
                for arm in ARMS[1:]
            ]
            partitions.append(pd.concat(streams, axis=1).assign(split=split))
        topics = pd.concat(partitions)[["split", "HDBSCAN", "KMeans"]].sort_index()
        source_bytes = topics.to_csv(lineterminator="\n").encode()
    else:
        topics = pd.read_csv(path).set_index("id")
        source_bytes = path.read_bytes().replace(b"\r\n", b"\n")
    if not topics.index.is_unique or set(topics.index) != set(train.id) | set(validation.id):
        raise ValueError("Topic assignment IDs differ from the shared split.")
    if topics[list(ARMS[1:])].isna().any().any():
        raise ValueError("Topic membership is missing for at least one pair.")
    training = topics.loc[train.id]
    held = topics.loc[validation.id]
    if not training.split.eq("train").all() or not held.split.eq("validation").all():
        raise ValueError("Topic assignments cross the train and validation boundary.")
    return training, held, source_bytes


def accuracy_delta(y, baseline, candidate, groups):
    difference = (candidate == y).astype(int) - (baseline == y).astype(int)
    codes, levels = pd.factorize(groups)
    sizes = np.bincount(codes)
    totals = np.bincount(codes, weights=difference)
    draws = np.random.default_rng(42).integers(len(levels), size=(4000, len(levels)))
    changes = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"accuracy_delta": float(difference.mean()),
            "group_bootstrap_95ci": np.quantile(changes, [0.025, 0.975]).tolist()}


def run(topics_path, out):
    out.mkdir(parents=True, exist_ok=True)
    ns, cols, _, train, validation = replay.load_inputs(record_submission=False)
    topic_train, topic_val, topic_bytes = align_assignments(topics_path, train, validation)
    y = train.label.to_numpy()
    y_val = validation.label.to_numpy()
    predictions = validation[["id", "label"]].copy()
    results = {}
    with threadpool_limits(limits=4):
        started = perf_counter()
        _, x, held = replay.fit_features(ns, cols, train, validation)
        feature_seconds = perf_counter() - started
        print(f"Shared feature fit and transform: {x.shape[1]} inputs in {feature_seconds:.1f} s", flush=True)

        # The two encoders learn their vocabularies from training rows.
        membership = {}
        for arm in ARMS[1:]:
            encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
            a = encoder.fit_transform(topic_train[[arm]])
            b = encoder.transform(topic_val[[arm]])
            membership[arm] = (a, b)

        for arm in ARMS:
            if arm in membership:
                t, v = membership[arm]
                x_fit = sparse.hstack([x, t], format="csr")
                x_val = sparse.hstack([held, v], format="csr")
            else:
                x_fit, x_val = x, held

            model = MLPClassifier(**replay.BASE_PARAMS, **replay.SUBMITTED)
            started = perf_counter()
            model.fit(x_fit, y)
            proba = model.predict_proba(x_val)
            pred = model.classes_[proba.argmax(axis=1)]
            seconds = perf_counter() - started
            predictions[f"{arm}_prediction"] = pred
            for label, scores in zip(model.classes_, proba.T):
                predictions[f"{arm}_probability_{label}"] = scores
            results[arm] = {
                "features": x_fit.shape[1], "epochs": model.n_iter_,
                "accuracy": accuracy_score(y_val, pred),
                "macro_f1": f1_score(y_val, pred, average="macro"),
                "macro_auroc": roc_auc_score(y_val, proba, multi_class="ovr"),
                "per_class_auroc": {
                    name: roc_auc_score(y_val == label, proba[:, label])
                    for label, name in enumerate(LABELS)
                },
                "confusion_matrix": confusion_matrix(y_val, pred).tolist(),
                "fit_predict_seconds": seconds,
            }
            if arm != "baseline":
                results[arm].update(accuracy_delta(
                    y_val, predictions.baseline_prediction.to_numpy(), pred, validation.group
                ))
            print(arm, json.dumps(results[arm]), flush=True)

    record = {
        "kaggle_version": 379906921, "kaggle_source": replay.SOURCE,
        "fit_settings": {**replay.BASE_PARAMS, **replay.SUBMITTED},
        "training_rows": len(train), "validation_rows": len(validation),
        "validation_premise_groups": int(validation.group.nunique()),
        "topic_assignments_sha256": hashlib.sha256(topic_bytes).hexdigest(),
        "fixed_width": False, "shared_feature_seconds": feature_seconds,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__,
                        "scikit-learn": sklearn.__version__, "threads": 4},
        "runs": results,
    }
    predictions.to_csv(out / "validation_predictions.csv", index=False, lineterminator="\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if topics_path.is_dir():
        (out / "topic_assignments.csv").write_bytes(topic_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topics", type=Path, default=Path("block2/colab_results/topic_assignments.csv"),
                        help="Saved assignment CSV or output directory of the topics stage")
    parser.add_argument("--out", type=Path, default=Path("artifacts/block2_mlp"))
    args = parser.parse_args()
    run(args.topics, args.out)


if __name__ == "__main__":
    main()
