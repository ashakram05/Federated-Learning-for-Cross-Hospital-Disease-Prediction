import unittest
from scripts.prepare_revised_data import fit_scaler, grouped_split


class RevisedDataTests(unittest.TestCase):
    def test_conflicting_labels_and_reduced_collisions_stay_together(self):
        rows = [(i, {"x": i // 2, "omitted": i, "y": i % 2}) for i in range(200)]
        splits, count = grouped_split(rows, ["x"], "y")
        self.assertEqual(count, 100)
        self.assertEqual(splits, grouped_split(rows, ["x"], "y")[0])
        owners = {i: split for split, ids in splits.items() for i in ids}
        self.assertEqual(len(owners), len(rows))
        for i in range(0, 200, 2):
            self.assertEqual(owners[i], owners[i+1])
        self.assertEqual({s: len(ids) for s, ids in splits.items()}, {"train": 128, "validation": 32, "test": 40})

    def test_scaler_ignores_heldout_values_and_handles_constant(self):
        rows = [(0, {"x": 1., "c": 4.}), (1, {"x": 3., "c": 4.}), (2, {"x": 100000., "c": 99.})]
        scaler = fit_scaler(rows, [0, 1], ["x", "c"])
        self.assertEqual(scaler["x"]["mean"], 2.)
        self.assertEqual(scaler["x"]["scale"], 1.)
        self.assertEqual(scaler["c"]["scale"], 1.)
        rows[2][1]["x"] = -100000.
        self.assertEqual(scaler, fit_scaler(rows, [0, 1], ["x", "c"]))


if __name__ == "__main__":
    unittest.main()
