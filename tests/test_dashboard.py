"""Exercise actual Streamlit rendering, selections and missing/malformed artifacts."""
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit not installed")
class DashboardTests(unittest.TestCase):
    def test_tasks_representations_and_hospitals(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.metric)
        self.assertGreaterEqual(len(app.table), 3)
        cardio = json.loads(Path("results/revised_v1/cardiovascular/centralized_baseline.json").read_text())
        self.assertAlmostEqual(float(app.table[1].value["Value"].iloc[0]), cardio["metrics"]["accuracy"])
        self.assert_matched_results(app, "cardiovascular")
        rounds = next(table.value for table in app.table
                      if {"Round", "Validation ROC-AUC"} <= set(table.value))
        self.assertEqual(rounds["Round"].tolist(), [1, 2])
        self.assertEqual(rounds["Hospitals"].tolist(), ["A, B, C"] * 2)
        self.assertAlmostEqual(rounds["Validation loss"].iloc[-1], 0.69949871301651)
        self.assertAlmostEqual(rounds["Validation ROC-AUC"].iloc[-1], 0.7081324484151031)
        smoke = next(table.value for table in app.table if "Loss" in table.value)
        self.assertEqual(smoke["Model"].tolist(),
                         ["Hospital A only", "Hospital B only", "Hospital C only", "FedAvg round 2"])
        app.selectbox[0].select("diabetes").run()
        self.assertFalse(app.exception)
        self.assertFalse(any(item.value == "Saved FedAvg simulation" for item in app.subheader))
        self.assert_matched_results(app, "diabetes_full")
        app.selectbox[1].select("reduced").run()
        summary = json.loads(Path("results/revised_partition_summary.json").read_text())
        for name in "ABC":
            app.selectbox[2].select(name).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.metric)
            expected = next(c["sample_count"] for c in summary["diabetes"]["clients"] if c["hospital"] == name)
            self.assertEqual(int(app.metric[0].value.replace(",", "")), expected)
        self.assertGreaterEqual(len(app.table), 3)
        reduced = json.loads(Path("results/revised_v1/diabetes/centralized_baseline_reduced.json").read_text())
        self.assertAlmostEqual(float(app.table[1].value["Value"].iloc[0]), reduced["metrics"]["accuracy"])
        self.assert_matched_results(app, "diabetes_reduced")

    def assert_matched_results(self, app, task):
        report = json.loads(Path(f"results/revised_v1/matched_fnn/{task}/result.json").read_text())
        comparison = next(table.value for table in app.table if "Average precision" in table.value)
        self.assertEqual(len(comparison), 5)
        fedavg = comparison[comparison["Model"] == "FedAvg"].iloc[0]
        self.assertAlmostEqual(fedavg["F1"], report["models"]["fedavg"]["test"]["f1"])
        rounds = next(table.value for table in app.table if "Uploaded array bytes" in table.value)
        self.assertEqual(rounds["Hospitals"].tolist(), ["A, B, C"] * report["max_passes_per_training_row"])
        network = json.loads(Path("results/revised_v1/network_fedavg/summary.json").read_text())
        traffic = next(table.value for table in app.table if "TCP payload bytes" in table.value)
        self.assertEqual(traffic["Seed"].tolist(), network["seeds"])
        self.assertEqual(traffic["TCP payload bytes"].tolist(), network["tasks"][task]["tcp_payload_bytes"])

    def test_missing_and_malformed_artifact(self):
        from streamlit.testing.v1 import AppTest
        original = Path.read_text
        for malformed in [False, True]:
            def read(path, *args, **kwargs):
                if path.name == "revised_partition_summary.json":
                    if malformed:
                        return "{bad json"
                    raise OSError("Test artifact unavailable")
                return original(path, *args, **kwargs)
            with patch.object(Path, "read_text", read):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertTrue(app.error)

    def test_absent_artifact_is_unavailable(self):
        from streamlit.testing.v1 import AppTest
        original = Path.exists
        def exists(path):
            return False if path.name == "revised_partition_summary.json" else original(path)
        with patch.object(Path, "exists", exists):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Unavailable:" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
