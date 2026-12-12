"""Focused final-evaluation checks using synthetic data only."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "evaluation", Path(__file__).resolve().parents[1] / "scripts/evaluate_phase2_baseline_test.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.classes = ["candidate_like", "false_positive_eb_or_variable", "reject_as_noise_or_artifact"]
        self.rows = pd.DataFrame(dict(epic_id=["a", "b", "c"], group_id=["ga", "gb", "gc"],
                                      model_physical_target=self.classes))
        self.predictions = self.rows.assign(predicted_class=self.classes[0])
        for i, c in enumerate(self.classes):
            self.predictions["probability__" + c] = [0.6, 0.3, 0.1][i]

    def test_coverage_and_normalization_fail_closed(self):
        evaluation.validate_predictions(self.predictions, self.rows, self.classes)
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluation.validate_predictions(self.predictions.iloc[:2], self.rows, self.classes)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluation.validate_predictions(pd.concat([self.predictions, self.predictions.iloc[:1]]), self.rows, self.classes)
        broken = self.predictions.copy()
        broken.loc[0, "probability__candidate_like"] = .7
        with self.assertRaisesRegex(ValueError, "normalization"):
            evaluation.validate_predictions(broken, self.rows, self.classes)

    def test_candidate_denominators_and_negative_sources(self):
        stats = evaluation.candidate_statistics(np.array([[8, 1, 1], [2, 6, 2], [3, 1, 6]]))
        self.assertEqual(stats["recovered"], 8)
        self.assertEqual(stats["eb_variable_false_positives"], 2)
        self.assertEqual(stats["noise_false_positives"], 3)
        self.assertAlmostEqual(stats["recovery"], .8)
        self.assertAlmostEqual(stats["contamination"], 5 / 13)
        self.assertAlmostEqual(stats["noise_false_positive_rate"], .3)

    def test_metrics_and_mismatch_detection(self):
        metrics = evaluation.calculate_metrics(self.predictions, self.classes)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 6)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 1 / 3)
        self.assertEqual(metrics["confusion_matrix"], [[1, 0, 0], [1, 0, 0], [1, 0, 0]])
        self.assertAlmostEqual(metrics["per_class"][self.classes[2]]["average_precision"], 1 / 3)
        with self.assertRaisesRegex(ValueError, "inconsistency"):
            evaluation.same_metrics(metrics, {"macro_f1": 1.0})

    def test_serialization_rounding_allows_no_material_parameter_change(self):
        evaluation.verify_parameters({"learning_rate": .05000000075, "depth": 5},
                                     {"learning_rate": .05000000074505806, "depth": 5})
        with self.assertRaisesRegex(ValueError, "parameter mismatch"):
            evaluation.verify_parameters({"depth": 6}, {"depth": 5})
        with self.assertRaisesRegex(ValueError, "numeric parameter mismatch"):
            evaluation.verify_parameters({"learning_rate": .051}, {"learning_rate": .05})


if __name__ == "__main__":
    unittest.main()
