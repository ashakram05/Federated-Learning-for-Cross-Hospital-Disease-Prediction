"""Fixed Logistic Regression baselines for verified revised_v1 data; preserve legacy results."""
import hashlib
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from verify_revised_data import verify


def metrics(model, frame, target):
    x, y = frame.drop(columns=target), frame[target]
    prediction = model.predict(x)
    probability = model.predict_proba(x)[:, list(model.classes_).index(1)]
    return {"accuracy": accuracy_score(y, prediction), "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0), "f1": f1_score(y, prediction, zero_division=0),
            "roc_auc": roc_auc_score(y, probability),
            "confusion_matrix_labels_0_1": confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def main():
    root = Path("data/processed/revised_v1")
    verify(root)
    versions = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy"]}
    for disease, prefix, target in [("cardiovascular", "", "cardio"), ("diabetes", "full_", "Diabetes_binary"),
                                    ("diabetes", "reduced_", "Diabetes_binary")]:
        paths = {s: root / disease / f"{prefix}{s}.csv" for s in ["train", "validation", "test"]}
        frames = {s: pd.read_csv(p) for s, p in paths.items()}
        train = frames["train"]
        for frame in frames.values():
            if list(frame.columns) != list(train.columns) or set(frame[target].unique()) != {0, 1}:
                raise ValueError("Mismatched schema or labels")
        model = LogisticRegression(max_iter=2000, random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(train.drop(columns=target), train[target])
        result = {"experiment": f"{disease}_{prefix}revised_v1_centralized_logistic_regression",
                  "protocol": "revised_v1", "status": "Completed", "target": target,
                  "features": list(train.drop(columns=target).columns), "model": model.get_params(),
                  "decision_threshold": 0.5, "iterations": model.n_iter_.tolist(),
                  "selection": "Fixed baseline configuration; no validation/test tuning or train+validation refit",
                  "python": platform.python_version(), "versions": versions,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "data_sha256": {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()},
                  "split_rows": {s: len(f) for s, f in frames.items()},
                  "validation_metrics": metrics(model, frames["validation"], target),
                  "metrics": metrics(model, frames["test"], target),
                  "limitations": ["Public data, simulated hospitals; no clinical or federated validation.",
                                  "Different splits from legacy results; not a matched legacy comparison."]}
        output = Path("results/revised_v1") / disease / f"centralized_baseline{('_' + prefix.rstrip('_')) if prefix else ''}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(output), "metrics": result["metrics"]}), flush=True)


if __name__ == "__main__":
    main()
