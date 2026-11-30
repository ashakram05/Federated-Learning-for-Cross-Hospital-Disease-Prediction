"""Check model exchange, training, persistence and input schema contracts."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from federated.model import build_model, dataset, probabilities
from scripts.train_centralized_fnn import load_split


class FNNTests(unittest.TestCase):
    def test_training_weight_exchange_and_checkpoint(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(256, 3)).astype(np.float32)
        y = (x[:, 0] > 0).astype(np.float32)
        model = build_model(3)
        original = probabilities(model, x)
        twin = build_model(3)
        np.testing.assert_array_equal(original, probabilities(twin, x))
        before = float(model.evaluate(dataset(x, y), verbose=0))
        model.fit(dataset(x, y, 32, training=True), epochs=15, verbose=0, shuffle=False)
        self.assertLess(float(model.evaluate(dataset(x, y), verbose=0)), before)
        expected = probabilities(model, x)
        self.assertGreater(float(np.mean((expected >= .5) == y)), .85)
        twin.set_weights(model.get_weights())
        np.testing.assert_allclose(expected, probabilities(twin, x), atol=1e-7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.keras"
            model.save(path)
            loaded = tf.keras.models.load_model(path)
            np.testing.assert_allclose(expected, probabilities(loaded, x), atol=1e-7)

    def test_reject_reordered_features_and_nonfinite_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.csv"
            pd.DataFrame({"b": [1, 2], "a": [3, 4], "y": [0, 1]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_split(path, "y", ["a", "b"])
            pd.DataFrame({"a": [np.inf, 2], "y": [0, 1]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_split(path, "y")


if __name__ == "__main__":
    unittest.main()
