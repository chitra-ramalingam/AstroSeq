"""Focused experiment safeguards; does not repeat the frozen scientific audits."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "baseline", Path(__file__).resolve().parents[1] / "scripts/train_phase2_baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class BaselineTests(unittest.TestCase):
    def test_hash_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen"
            path.write_text("original")
            expected = baseline.sha(path)
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                baseline.verify_hash(path, expected)

    def test_parquet_loader_excludes_poisoned_test_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.parquet"
            pd.DataFrame({"epic_id": ["a", "b", "c"], "value": ["1", "2", "TEST_MUST_NOT_BE_USED"]}).to_parquet(path)
            manifest = pd.DataFrame({"epic_id": ["a", "b", "c"], "group_id": ["ga", "gb", "gc"],
                                     "partition": ["train", "validation", "test"],
                                     "model_physical_target": baseline.CLASSES})
            frames = baseline.load_development(manifest, ["value"], path)
            self.assertEqual(set(frames), {"train", "validation"})
            self.assertEqual(frames["train"].value.astype(float).tolist(), [1.0])
            self.assertEqual(frames["validation"].value.astype(float).tolist(), [2.0])
            manifest.loc[1, "group_id"] = "ga"
            with self.assertRaisesRegex(ValueError, "groups overlap"):
                baseline.load_development(manifest, ["value"], path)

    def test_majority_metrics_keep_zero_recall_classes_and_score_ap(self):
        y = np.array([0, 0, 1, 2])
        scores = np.array([[1., 0., 0.]] * 4)
        m = baseline.metrics(y, scores, baseline.CLASSES)
        self.assertAlmostEqual(m["balanced_accuracy"], 1 / 3)
        self.assertAlmostEqual(m["macro_f1"], 2 / 9)
        self.assertEqual(m["confusion_matrix"], [[2, 0, 0], [1, 0, 0], [1, 0, 0]])
        self.assertEqual(m["per_class"][baseline.CLASSES[2]]["support"], 1)
        self.assertAlmostEqual(m["per_class"][baseline.CLASSES[2]]["average_precision"], .25)


if __name__ == "__main__":
    unittest.main()
