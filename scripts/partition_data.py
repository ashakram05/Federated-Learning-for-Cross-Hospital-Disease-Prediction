"""Generate provisional three-hospital manifests from legacy training splits."""
import csv
import argparse
import hashlib
import json
import platform
import random
from collections import Counter
from pathlib import Path


def partition(labels, seed=42, alpha=0.5):
    rng = random.Random(seed)
    clients = [[], [], []]
    for label in sorted(set(labels)):
        indices = [i for i, value in enumerate(labels) if value == label]
        rng.shuffle(indices)
        draws = [rng.gammavariate(alpha, 1) for _ in clients]
        weights = [value / sum(draws) for value in draws]
        cuts = [int(len(indices) * weights[0]), int(len(indices) * sum(weights[:2]))]
        for client, subset in zip(clients, (indices[:cuts[0]], indices[cuts[0]:cuts[1]], indices[cuts[1]:])):
            client.extend(subset)
    if any(not client for client in clients):
        raise ValueError("Empty hospital; review seed/protocol rather than silently resampling")
    return [sorted(client) for client in clients]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revised", action="store_true", help="Use verified revised_v1 training data and separate outputs")
    args = parser.parse_args()
    data_root = Path("data/processed/revised_v1" if args.revised else "data/processed")
    manifest_root = Path("data/federated/revised_v1" if args.revised else "data/federated")
    if args.revised:
        from verify_revised_data import verify
        verify(data_root)
    summaries = {}
    for disease, prefix, target in [("cardiovascular", "", "cardio"), ("diabetes", "full_", "Diabetes_binary")]:
        path = data_root / disease / f"{prefix}train.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        labels = [row[target] for row in rows]
        if set(labels) != {"0", "1"}:
            raise ValueError("Expected binary labels 0 and 1")
        sources = {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()}
        if disease == "diabetes":
            reduced_path = path.with_name("reduced_train.csv")
            with reduced_path.open(newline="", encoding="utf-8") as handle:
                reduced = list(csv.DictReader(handle))
            if len(reduced) != len(rows) or any(any(row[c] != other[c] for c in other) for row, other in zip(rows, reduced)):
                raise ValueError("Full/reduced rows are not aligned")
            sources[reduced_path.as_posix()] = hashlib.sha256(reduced_path.read_bytes()).hexdigest()
        clients = partition(labels)
        flattened = [i for client in clients for i in client]
        if sorted(flattened) != list(range(len(rows))):
            raise ValueError("Partition must cover each training row exactly once")
        folder = manifest_root / disease
        folder.mkdir(parents=True, exist_ok=True)
        info = dict(status="Revised v1: verified group-disjoint splits; training only" if args.revised else "Provisional: legacy split content overlap unresolved", seed=42, alpha=0.5,
                    method="Classwise normalized Gamma draws (Dirichlet), shuffled rows, cumulative floor allocation",
                    python=platform.python_version(), source_sha256=sources, target=target,
                    index_definition="Zero-based training CSV data row, excluding header", clients=[])
        for name, indices in zip("ABC", clients):
            file = folder / f"hospital_{name}_indices.json"
            file.write_text(json.dumps(indices) + "\n", encoding="utf-8")
            info["clients"].append(dict(hospital=name, sample_count=len(indices),
                                        class_counts=dict(Counter(labels[i] for i in indices)),
                                        manifest=file.as_posix()))
        summaries[disease] = info
    output = Path("results/revised_partition_summary.json" if args.revised else "results/partition_summary.json")
    output.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
