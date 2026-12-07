"""Train shared FNN on verified revised splits; select by validation loss only."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix, log_loss)
from federated.model import build_model, dataset, probabilities
from scripts.verify_revised_data import verify

TASKS = {"cardiovascular": ("cardiovascular", "", "cardio"),
         "diabetes_full": ("diabetes", "full_", "Diabetes_binary"),
         "diabetes_reduced": ("diabetes", "reduced_", "Diabetes_binary")}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split(path, target, features=None):
    frame = pd.read_csv(path)
    columns = [c for c in frame.columns if c != target]
    if target not in frame or (features is not None and columns != features):
        raise ValueError("Mismatched feature schema")
    x = frame[columns].to_numpy(dtype=np.float32)
    y = frame[target].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or set(y) != {0, 1}:
        raise ValueError("Expected finite data and both binary labels")
    return x, y, columns


def evaluate(model, x, y, threshold=0.5):
    p = probabilities(model, x)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predictions")
    predicted = (p >= threshold).astype(int)
    return {"accuracy": float(accuracy_score(y, predicted)),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "binary_crossentropy": float(log_loss(y, p, labels=[0, 1])),
            "confusion_matrix_labels_0_1": confusion_matrix(y, predicted, labels=[0, 1]).tolist()}


def train(task, output, epochs, batch_size):
    disease, prefix, target = TASKS[task]
    paths = {s: Path("data/processed/revised_v1") / disease / f"{prefix}{s}.csv"
             for s in ("train", "validation", "test")}
    x, y, features = load_split(paths["train"], target)
    vx, vy, _ = load_split(paths["validation"], target, features)
    tf.keras.backend.clear_session()
    model = build_model(len(features))
    folder = output / task
    folder.mkdir(parents=True)
    checkpoint = folder / "model.keras"
    started = time.perf_counter()
    history = model.fit(dataset(x, y, batch_size, training=True),
                        validation_data=dataset(vx, vy, batch_size), epochs=epochs, shuffle=False,
                        callbacks=[tf.keras.callbacks.TerminateOnNaN(),
                                   tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss",
                                                                      save_best_only=True)], verbose=2)
    values = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    if len(values["loss"]) != epochs or not all(np.isfinite(v).all() for v in values.values()):
        raise RuntimeError("Training incomplete or nonfinite")
    model = tf.keras.models.load_model(checkpoint)
    validation_metrics = evaluate(model, vx, vy)
    # Test is loaded only after training and checkpoint selection have finished.
    tx, ty, _ = load_split(paths["test"], target, features)
    result = {"experiment": f"{task}_revised_v1_centralized_fnn", "status": "Completed",
              "protocol": "revised_v1", "target": target, "features": features,
              "configuration": {"hidden_units": [64, 32], "activation": "relu", "dropout": 0.3,
                                "output": "sigmoid", "optimizer": "Adam", "learning_rate": 0.001,
                                "loss": "binary_crossentropy", "seed": 42, "batch_size": batch_size,
                                "epochs": epochs, "class_weight": None, "shuffle": True},
              "decision_threshold": 0.5, "parameter_count": model.count_params(),
              "selection": "Lowest validation loss; no test tuning or train+validation refit",
              "selected_epoch": int(np.argmin(values["val_loss"]) + 1), "history": values,
              "validation_metrics": validation_metrics, "metrics": evaluate(model, tx, ty),
              "split_rows": {"train": len(y), "validation": len(vy), "test": len(ty)},
              "data_sha256": {s: digest(p) for s, p in paths.items()},
              "code_sha256": {p: digest(p) for p in ["federated/model.py", "scripts/train_centralized_fnn.py"]},
              "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
              "python": platform.python_version(),
              "versions": {p: importlib.metadata.version(p) for p in ["tensorflow", "keras", "numpy", "pandas", "scikit-learn"]},
              "devices": [d.name for d in tf.config.list_physical_devices()],
              "elapsed_seconds": time.perf_counter() - started,
              "limitations": ["Single-seed centralized experiment; not federated or clinical validation.",
                              "Shared centrally fitted preprocessing; no privacy guarantee.",
                              "Future FL comparisons must document training budget differences."]}
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"task": task, "selected_epoch": result["selected_epoch"], "metrics": result["metrics"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", *TASKS], default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("results/revised_v1/fnn"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    tasks = list(TASKS) if args.task == "all" else [args.task]
    if any((args.output / task).exists() for task in tasks):
        parser.error("Output exists; use a new --output directory to preserve experiments")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    verify()
    for task in tasks:
        train(task, args.output, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
