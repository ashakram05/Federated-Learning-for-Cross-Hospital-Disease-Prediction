"""Train cardiovascular hospital-only FNNs and save shared validation metrics."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_centralized_fnn import TASKS, digest, evaluate, load_split
from federated.model import build_model, dataset
import numpy as np
import tensorflow as tf
from scripts.partition_data import partition


def load_cardiovascular_clients():
    return load_clients("cardiovascular")


def load_clients(task):
    disease, prefix, target = TASKS[task]
    root = Path("data/processed/revised_v1") / disease
    train, validation = root / f"{prefix}train.csv", root / f"{prefix}validation.csv"
    summary = json.loads(Path("results/revised_partition_summary.json").read_text())[disease]
    hashes = {"train": digest(train), "validation": digest(validation)}
    if hashes["train"] != summary["source_sha256"][train.as_posix()]:
        raise ValueError("Training CSV differs from the saved partition source")
    x, y, features = load_split(train, target)
    vx, vy, _ = load_split(validation, target, features)
    clients = partition([str(int(label)) for label in y], seed=42, alpha=0.5)
    if sorted(i for ids in clients for i in ids) != list(range(len(y))):
        raise ValueError("Hospital partitions do not cover training rows exactly once")
    expected = [
        (name, len(ids), {str(label): int(sum(y[ids] == label)) for label in (0, 1)})
        for name, ids in zip("ABC", clients)
    ]
    saved = [(c["hospital"], c["sample_count"], c["class_counts"]) for c in summary["clients"]]
    if expected != saved or summary["seed"] != 42 or summary["alpha"] != 0.5:
        raise ValueError("Hospital partitions differ from the saved summary")
    return x, y, vx, vy, features, clients, expected, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("results/revised_v1/local_fnn/cardiovascular/result.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new --output file")

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    x, y, vx, vy, features, clients, expected, hashes = load_cardiovascular_clients()
    results = []
    for (name, count, classes), ids in zip(expected, clients):
        print(f"Training Hospital {name} on {count} rows", flush=True)
        tf.keras.backend.clear_session()
        model = build_model(len(features), seed=42)
        history = model.fit(dataset(x[ids], y[ids], batch_size=256, training=True),
                            epochs=2, shuffle=False, verbose=2)
        losses = history.history["loss"]
        if len(losses) != 2 or not np.isfinite(losses).all():
            raise RuntimeError(f"Hospital {name} training incomplete or nonfinite")
        results.append({"hospital": name, "training_samples": count, "class_counts": classes,
                        "training_loss": losses, "validation_metrics": evaluate(model, vx, vy)})

    result = {"task": "cardiovascular", "protocol": "revised_v1", "data_sha256": hashes,
              "validation_rows": len(vy), "test_evaluated": False, "seed": 42, "alpha": 0.5,
              "epochs": 2, "batch_size": 256, "decision_threshold": 0.5,
              "optimizer_state": "retained across both epochs", "hospitals": results}
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(payload)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
