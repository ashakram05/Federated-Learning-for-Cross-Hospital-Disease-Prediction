"""Compare centralized, hospital-local and sequential FedAvg FNNs on revised splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_recall_curve

from federated.model import build_model, dataset, probabilities
from scripts.train_cardiovascular_fedavg import train_fedavg
from scripts.train_centralized_fnn import TASKS, digest, evaluate, load_split
from scripts.train_local_fnn import load_clients


def train_checkpoint(x, y, vx, vy, epochs, checkpoint):
    tf.keras.backend.clear_session()
    model = build_model(x.shape[1])
    history = model.fit(
        dataset(x, y, 256, training=True),
        validation_data=dataset(vx, vy, 256),
        epochs=epochs,
        shuffle=False,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.TerminateOnNaN(),
            tf.keras.callbacks.ModelCheckpoint(str(checkpoint), save_best_only=True),
        ],
    ).history
    if len(history["loss"]) != epochs or not np.isfinite(list(history.values())).all():
        raise RuntimeError(f"Training failed for {checkpoint}")
    return int(np.argmin(history["val_loss"]) + 1)


def freeze(task, checkpoint, selected_step, vx, vy):
    model = tf.keras.models.load_model(checkpoint, compile=False)
    threshold = 0.5
    if TASKS[task][0] == "diabetes":
        precision, recall, thresholds = precision_recall_curve(vy, probabilities(model, vx))
        total = precision[:-1] + recall[:-1]
        f1 = np.divide(2 * precision[:-1] * recall[:-1], total,
                       out=np.zeros_like(total), where=total > 0)
        threshold = float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])
    return {
        "checkpoint_sha256": digest(checkpoint),
        "selected_step": selected_step,
        "threshold": threshold,
        "validation_at_0_5": evaluate(model, vx, vy),
        "validation": evaluate(model, vx, vy, threshold),
    }


def compare(task, epochs, output):
    data = load_clients(task)
    x, y, vx, vy, features, clients, hospitals, hashes = data
    output.mkdir(parents=True)
    checkpoints = {"centralized": output / "centralized.keras"}
    selected = {"centralized": train_checkpoint(x, y, vx, vy, epochs, checkpoints["centralized"])}
    for (hospital, _, _), indices in zip(hospitals, clients):
        name = f"hospital_{hospital}"
        checkpoints[name] = output / f"{name}.keras"
        selected[name] = train_checkpoint(x[indices], y[indices], vx, vy, epochs, checkpoints[name])
    checkpoints["fedavg"] = output / "fedavg" / "model.keras"
    selected["fedavg"] = train_fedavg(task, epochs, output / "fedavg", data)

    models = {name: freeze(task, path, selected[name], vx, vy) for name, path in checkpoints.items()}
    report = {
        "task": task, "protocol": "revised_v1", "seed": 42, "batch_size": 256,
        "max_passes_per_training_row": epochs,
        "checkpoint_rule": "Lowest validation cross-entropy; earliest step breaks ties",
        "threshold_rule": "Diabetes: maximum validation F1, highest threshold breaks ties; cardiovascular: 0.5",
        "optimizer_state": "Retained across centralized/local epochs; reset each FedAvg client round",
        "data_sha256": hashes, "features": features, "models": models,
    }
    (output / "selection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    disease, prefix, target = TASKS[task]
    test = Path("data/processed/revised_v1") / disease / f"{prefix}test.csv"
    tx, ty, _ = load_split(test, target, features)
    hashes["test"] = digest(test)
    report["test_rows"] = len(ty)
    for name, path in checkpoints.items():
        model = tf.keras.models.load_model(path, compile=False)
        models[name]["test"] = evaluate(model, tx, ty, models[name]["threshold"])
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved held-out comparison for {task} to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", *TASKS], default="all")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = list(TASKS) if args.task == "all" else [args.task]
    if args.epochs < 1 or any((args.output / task).exists() for task in tasks):
        parser.error("Choose a positive epoch budget and fresh task output directories")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    for task in tasks:
        compare(task, args.epochs, args.output / task)


if __name__ == "__main__":
    main()
