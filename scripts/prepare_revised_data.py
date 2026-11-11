"""Create separate, group-disjoint 64/16/20 datasets; standard library only."""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
from collections import Counter, defaultdict
from pathlib import Path

RATIOS = {"train": 0.64, "validation": 0.16, "test": 0.20}
DROP_REDUCED = {"GenHlth", "PhysHlth", "DiffWalk"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(path, disease):
    target = "cardio" if disease == "cardiovascular" else "Diabetes_binary"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=";" if disease == "cardiovascular" else ",")
        columns = [c for c in reader.fieldnames if c != "id"]
        rows, seen, stats = [], set(), Counter()
        for source_index, raw in enumerate(reader):
            stats["source_rows"] += 1
            row = {c: float(raw[c]) for c in columns}
            if any(not math.isfinite(v) for v in row.values()):
                raise ValueError("Missing or nonfinite data: define a train-only handling policy first")
            if row[target] not in (0, 1):
                raise ValueError("Expected binary target")
            key = tuple(row[c] for c in columns)
            if key in seen:
                stats["duplicates_removed"] += 1
                continue
            seen.add(key)
            if disease == "cardiovascular":
                if not (70 <= row["ap_hi"] <= 250 and 40 <= row["ap_lo"] <= 200
                        and row["ap_hi"] >= row["ap_lo"] and 100 <= row["height"] <= 220
                        and 30 <= row["weight"] <= 200):
                    stats["outliers_removed"] += 1
                    continue
                row["age"] = round(row["age"] / 365.25, 1)
                if row["gender"] not in (1, 2):
                    raise ValueError("Unexpected gender code")
                row["gender"] -= 1
            else:
                if row["BMI"] > 60:
                    stats["bmi_capped"] += 1
                row["BMI"] = min(row["BMI"], 60)
                for c in columns:
                    if c not in ("BMI", "MentHlth", "PhysHlth") and not row[c].is_integer():
                        raise ValueError(f"Noninteger categorical code: {c}")
            rows.append((source_index, row))
    return columns, target, rows, dict(stats)


def grouped_split(rows, features, target, seed=42):
    groups = defaultdict(list)
    for index, (_, row) in enumerate(rows):
        groups[tuple(row[c] for c in features)].append(index)
    items = list(groups.values())
    random.Random(seed).shuffle(items)
    items.sort(key=len, reverse=True)  # Random tie order; largest indivisible groups first.
    totals = Counter(int(row[target]) for _, row in rows)
    if set(totals) != {0, 1}:
        raise ValueError("Both classes required")
    counts = {split: Counter() for split in RATIOS}
    splits = {split: [] for split in RATIOS}
    for indices in items:
        labels = Counter(int(rows[i][1][target]) for i in indices)
        def cost(split):
            # Incremental normalized squared class-count error against target ratios.
            return sum(((counts[split][label] + labels[label] - RATIOS[split] * total) ** 2
                        - (counts[split][label] - RATIOS[split] * total) ** 2)
                       / (RATIOS[split] * total) for label, total in totals.items())
        chosen = min(RATIOS, key=cost)
        splits[chosen].extend(indices)
        counts[chosen].update(labels)
    for split in splits:
        splits[split].sort()
        if set(counts[split]) != {0, 1}:
            raise ValueError("A split lacks a class; review group structure")
    return splits, len(groups)


def fit_scaler(rows, indices, columns):
    if not indices:
        raise ValueError("Empty training split")
    scaler = {}
    for column in columns:
        mean = math.fsum(rows[i][1][column] for i in indices) / len(indices)
        variance = math.fsum((rows[i][1][column] - mean) ** 2 for i in indices) / len(indices)
        scaler[column] = {"mean": mean, "scale": math.sqrt(variance) if variance else 1.0,
                          "variance_ddof_0": variance}
    return scaler


def prepare(disease, source, output):
    columns, target, rows, cleaning = clean(source, disease)
    features = [c for c in columns if c != target and (disease != "diabetes" or c not in DROP_REDUCED)]
    splits, group_count = grouped_split(rows, features, target)
    group_sets = {s: {tuple(rows[i][1][c] for c in features) for i in ids} for s, ids in splits.items()}
    overlaps = {f"{a}/{b}": len(group_sets[a] & group_sets[b])
                for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]}
    if any(overlaps.values()) or sorted(i for ids in splits.values() for i in ids) != list(range(len(rows))):
        raise ValueError("Invalid split coverage or overlap")
    folder = output / disease
    folder.mkdir(parents=True)
    variants = {"": columns} if disease == "cardiovascular" else {
        "full_": columns, "reduced_": [c for c in columns if c not in DROP_REDUCED]}
    scaled = ["age", "height", "weight", "ap_hi", "ap_lo"] if disease == "cardiovascular" else ["BMI", "MentHlth", "PhysHlth"]
    scaler = fit_scaler(rows, splits["train"], scaled)
    files = {}
    for prefix, selected in variants.items():
        for split, indices in splits.items():
            path = folder / f"{prefix}{split}.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=selected)
                writer.writeheader()
                for i in indices:
                    row = rows[i][1]
                    writer.writerow({c: (row[c] - scaler[c]["mean"]) / scaler[c]["scale"]
                                     if c in scaler else int(row[c]) for c in selected})
            files[path.as_posix()] = digest(path)
    (folder / "scaler.json").write_text(json.dumps({"fit_split": "train", "columns": scaler}, indent=2) + "\n")
    (folder / "source_row_indices.json").write_text(json.dumps({s: [rows[i][0] for i in ids] for s, ids in splits.items()}) + "\n")
    return {"source": source.as_posix(), "source_sha256": digest(source), "target": target,
            "cleaning": cleaning, "retained_rows": len(rows), "unique_feature_groups": group_count,
            "group_features": features, "group_overlap": overlaps, "output_sha256": files,
            "splits": {s: {"rows": len(ids), "class_counts": dict(Counter(int(rows[i][1][target]) for i in ids))}
                       for s, ids in splits.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/revised_v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a new version/path. Existing data will not be overwritten.")
    sources = {"cardiovascular": Path("data/raw/cardiovascular/cardio_train.csv"),
               "diabetes": Path("data/raw/diabetes/diabetes_binary_health_indicators_BRFSS2015.csv")}
    expected = json.loads(Path("results/raw_data_audit.json").read_text(encoding="utf-8"))
    for source in sources.values():
        if digest(source) != expected[source.as_posix()]["sha256"]:
            raise ValueError(f"Raw bytes differ from audited hash: {source}")
    summary = {"protocol": "revised_v1", "seed": 42, "target_ratios": RATIOS,
               "python": platform.python_version(), "script_sha256": digest(Path(__file__)),
               "method": "Largest feature groups first; seeded tie shuffle; minimize normalized squared class-count error",
               "limitations": ["Content grouping does not establish patient identity or external hospital generalization.",
                               "Shared scaler is fit centrally on simulated training data; not private distributed preprocessing.",
                               "Kaggle version unknown; received raw bytes pinned by SHA-256."],
               "datasets": {d: prepare(d, source, args.output) for d, source in sources.items()}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    Path("results/revised_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({d: info["splits"] for d, info in summary["datasets"].items()}, indent=2))


if __name__ == "__main__":
    main()
