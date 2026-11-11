"""Independently check generated files, source coverage, scaling and split overlap."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def verify(root=Path("data/processed/revised_v1")):
    summary = json.loads((root / "summary.json").read_text())
    report = {}
    for disease, info in summary["datasets"].items():
        folder = root / disease
        manifests = json.loads((folder / "source_row_indices.json").read_text())
        ids = [i for indices in manifests.values() for i in indices]
        assert len(set(ids)) == len(ids) == info["retained_rows"], "Source row reuse"
        assert hashlib.sha256(Path(info["source"]).read_bytes()).hexdigest() == info["source_sha256"]
        scaler = json.loads((folder / "scaler.json").read_text())["columns"]
        variant_groups = {}
        variants = [""] if disease == "cardiovascular" else ["full_", "reduced_"]
        full_rows = {}
        for prefix in variants:
            groups = {}
            for split in ("train", "validation", "test"):
                path = folder / f"{prefix}{split}.csv"
                assert hashlib.sha256(path.read_bytes()).hexdigest() == info["output_sha256"][path.as_posix()]
                with path.open(newline="") as handle:
                    reader = csv.DictReader(handle)
                    columns = [c for c in reader.fieldnames if c != info["target"]]
                    rows = list(reader)
                assert len(rows) == len(manifests[split]) == info["splits"][split]["rows"]
                assert Counter(row[info["target"]] for row in rows) == Counter(
                    {str(k): v for k, v in info["splits"][split]["class_counts"].items()})
                assert all(math.isfinite(float(v)) for row in rows for v in row.values())
                groups[split] = {tuple(row[c] for c in columns) for row in rows}
                if split == "train":
                    for c, parameters in scaler.items():
                        if c in columns:
                            values = [float(row[c]) for row in rows]
                            assert abs(math.fsum(values) / len(values)) < 1e-9
                            variance = math.fsum(v*v for v in values) / len(values)
                            assert abs(variance - (1 if parameters["variance_ddof_0"] else 0)) < 1e-9
                if prefix == "full_":
                    full_rows[split] = rows
                elif prefix == "reduced_":
                    assert all(all(row[c] == full[c] for c in row) for row, full in zip(rows, full_rows[split]))
            pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
            overlaps = {f"{a}/{b}": len(groups[a] & groups[b]) for a, b in pairs}
            assert not any(overlaps.values()), "Cross-split feature collision"
            variant_groups[prefix or "cardiovascular"] = overlaps
        report[disease] = {"source_indices_unique": True, "output_hashes_match": True,
                           "training_scaled_mean_variance_verified": True,
                           "feature_vector_overlap": variant_groups}
    return report


if __name__ == "__main__":
    report = verify()
    Path("results/revised_data_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
