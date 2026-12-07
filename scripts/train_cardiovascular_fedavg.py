"""Run sequential Flower FedAvg with a fixed budget and validation-loss selection."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_local_fnn import load_clients
from scripts.train_centralized_fnn import TASKS, digest, evaluate
from federated.model import build_model, dataset
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg
import numpy as np
import tensorflow as tf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--task", choices=TASKS, default="cardiovascular")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.output.exists():
        parser.error("Choose a positive round budget and a new output directory")

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    comparison_data = load_clients(args.task)
    train_fedavg(args.task, args.rounds, args.output, comparison_data)


def train_fedavg(task, rounds, output, comparison_data):
    x, y, vx, vy, features, clients, _, hashes = comparison_data
    output.mkdir(parents=True)
    strategy = FedAvg(min_fit_clients=3, min_available_clients=3, accept_failures=False)
    global_model = build_model(len(features))
    weights = global_model.get_weights()
    best_loss = float("inf")
    selected_round = None
    history = []
    checkpoint = output / "model.keras"
    for round_number in range(1, rounds + 1):
        updates, participation = [], []
        for client_id, (hospital, ids) in enumerate(zip("ABC", clients)):
            tf.keras.backend.clear_session()
            model = build_model(len(features), seed=42 + 3 * round_number + client_id)
            model.set_weights(weights)
            fit = model.fit(dataset(x[ids], y[ids], 256, training=True),
                            epochs=1, shuffle=False, verbose=0)
            updated = model.get_weights()
            loss = float(fit.history["loss"][-1])
            if not np.isfinite(loss) or not all(np.isfinite(w).all() for w in updated):
                raise RuntimeError(f"Nonfinite client update in round {round_number}, hospital {hospital}")
            response = FitRes(status=Status(code=Code.OK, message=""),
                              parameters=ndarrays_to_parameters(updated), num_examples=len(ids), metrics={})
            updates.append((None, response))
            participation.append({"hospital": hospital, "samples": len(ids), "loss": loss,
                                  "payload_bytes": sum(w.nbytes for w in updated)})

        parameters, _ = strategy.aggregate_fit(round_number, updates, failures=[])
        if parameters is None:
            raise RuntimeError(f"Aggregation returned no weights in round {round_number}")
        weights = parameters_to_ndarrays(parameters)
        global_model.set_weights(weights)
        metrics = evaluate(global_model, vx, vy)
        history.append({"round": round_number, "clients": participation, "validation_metrics": metrics})
        loss = metrics["binary_crossentropy"]
        if loss < best_loss:
            best_loss, selected_round = loss, round_number
            global_model.save(checkpoint)
        (output / "rounds.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
        print(f"Round {round_number}/{rounds}: validation loss {loss:.6f}, "
              f"ROC-AUC {metrics['roc_auc']:.6f}", flush=True)

    reloaded = tf.keras.models.load_model(checkpoint, compile=False)
    selected_metrics = history[selected_round - 1]["validation_metrics"]
    if evaluate(reloaded, vx, vy) != selected_metrics:
        raise RuntimeError("Reloaded checkpoint does not reproduce selected validation metrics")
    result = {
        "status": "Completed", "experiment": "sequential_flower_fedavg", "task": task,
        "rounds": rounds, "local_epochs": 1, "batch_size": 256, "seed": 42, "alpha": 0.5,
        "decision_threshold": 0.5, "optimizer_state": "reset every client/round",
        "selection": "Lowest validation binary cross-entropy, earliest round wins ties",
        "selected_round": selected_round, "validation_metrics": selected_metrics, "history": history,
        "validation_rows": len(vy), "test_evaluated": False, "data_sha256": hashes,
        "checkpoint_sha256": digest(checkpoint), "features": features,
        "versions": {p: importlib.metadata.version(p) for p in ("tensorflow", "flwr", "numpy", "keras")},
        "limitations": ["Sequential simulation with one seed.",
                        "Payload bytes count uploaded model arrays before serialization."],
    }
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
    print(f"Selected round {selected_round}. Saved {output}", flush=True)
    return selected_round


if __name__ == "__main__":
    main()
