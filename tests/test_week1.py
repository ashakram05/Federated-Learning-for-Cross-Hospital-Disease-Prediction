import json
import unittest
from pathlib import Path

from scripts.partition_data import partition


class PartitionTests(unittest.TestCase):
    def test_partition_reproducibility_and_coverage(self):
        labels = ["0"] * 1000 + ["1"] * 200
        clients = partition(labels)
        self.assertEqual(clients, partition(labels))
        self.assertEqual(sorted(i for client in clients for i in client), list(range(len(labels))))
        self.assertTrue(all(clients))
        self.assertNotEqual([sum(labels[i] == "1" for i in c) / len(c) for c in clients], [1/6]*3)

    def test_saved_manifests_match_summary_and_sources(self):
        import csv
        import hashlib
        summary = {}
        for file in ["results/partition_summary.json", "results/revised_partition_summary.json"]:
            summary.update({file + key: value for key, value in json.loads(Path(file).read_text()).items()})
        for info in summary.values():
            for source, digest in info["source_sha256"].items():
                self.assertEqual(hashlib.sha256(Path(source).read_bytes()).hexdigest(), digest)
            source = next(iter(info["source_sha256"]))
            with open(source, newline="") as handle:
                labels = [row[info["target"]] for row in csv.DictReader(handle)]
            all_indices = []
            for client in info["clients"]:
                indices = json.loads(Path(client["manifest"]).read_text())
                self.assertEqual(len(indices), client["sample_count"])
                for label, count in client["class_counts"].items():
                    self.assertEqual(sum(labels[i] == label for i in indices), count)
                all_indices.extend(indices)
            self.assertEqual(sorted(all_indices), list(range(len(labels))))


if __name__ == "__main__":
    unittest.main()
