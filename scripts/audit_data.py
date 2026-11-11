"""Inspect existing processed CSVs without modifying records (standard library only)."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def inspect(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    target = "cardio" if "cardio" in columns else "Diabetes_binary"
    fingerprints = Counter(tuple(row[c] for c in columns) for row in rows)
    feature_fingerprints = set(tuple(row[c] for c in columns if c != target) for row in rows)
    missing = sum(v.strip() == "" for row in rows for v in row.values())
    nonfinite = 0
    types = {}
    for column in columns:
        values = [float(row[column]) for row in rows if row[column].strip()]
        nonfinite += sum(not math.isfinite(v) for v in values)
        types[column] = "integer-valued" if all(v.is_integer() for v in values) else "float"
    summary = dict(path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   rows=len(rows), columns=columns, target=target,
                   labels=dict(Counter(row[target] for row in rows)), missing_cells=missing,
                   nonfinite_cells=nonfinite, numeric_types=types,
                   duplicate_rows=sum(n - 1 for n in fingerprints.values()))
    return summary, fingerprints, feature_fingerprints


def main():
    results = {}
    for folder, prefix in [("cardiovascular", ""), ("diabetes", "full_"), ("diabetes", "reduced_")]:
        train, train_rows, train_features = inspect(Path(f"data/processed/{folder}/{prefix}train.csv"))
        test, test_rows, test_features = inspect(Path(f"data/processed/{folder}/{prefix}test.csv"))
        results[folder + ("_" + prefix.rstrip("_") if prefix else "")] = {
            "train": train, "test": test,
            "shared_unique_complete_rows": len(train_rows.keys() & test_rows.keys()),
            "shared_unique_feature_vectors": len(train_features & test_features),
        }
    output = Path("results/data_audit.json")
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
