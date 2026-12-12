"""Denominator and selection checks using synthetic data only."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    'selective_vetting', Path(__file__).resolve().parents[1] / 'scripts/experiment_phase2_selective_vetting_v1.py')
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)


class SelectiveVettingTests(unittest.TestCase):
    def test_full_support_and_margin_equality(self):
        result = EXPERIMENT.metrics(np.array([0, 0, 0, 1, 2]), np.array([0, 1, 2, 0, 2]),
                                    np.array([.5, .1, .6, .7, .8]), .5)
        self.assertEqual(result['counts']['accepted'], 4)
        self.assertEqual(result['counts']['candidate_like__review'], 1)
        self.assertEqual(result['rates']['candidate_like__recall_full_support'], 1 / 3)
        self.assertEqual(result['rates']['candidate_contamination_eb'], .5)
        self.assertEqual(result['counts']['true_candidates_accepted_as_noise'], 1)

    def test_label_free_smallest_grid_threshold(self):
        scores = np.array([[.34, .33, .33]] + [[.9, .05, .05]] * 4)
        threshold, workloads = EXPERIMENT.select_threshold(scores)
        self.assertEqual(threshold, .05)
        self.assertEqual(workloads[0]['review_fraction'], 0)
        self.assertEqual(workloads[1]['review_fraction'], .2)
        with self.assertRaises(RuntimeError):
            EXPERIMENT.select_threshold(np.array([[1., 0., 0.]]))

    def test_zero_margin_baseline_and_undefined_precision(self):
        y, pred, margin = np.array([0, 1]), np.array([0, 0]), np.array([0., .4])
        self.assertEqual(EXPERIMENT.metrics(y, pred, margin, 0)['counts']['accepted'], 2)
        self.assertIsNone(EXPERIMENT.metrics(y, pred, margin, .5)['rates']['candidate_like__precision'])

    def test_bootstrap_keeps_whole_components(self):
        # Each group contains one correct and one incorrect accepted prediction.
        # Whole-group sampling must preserve a 50% error rate in every draw.
        result = EXPERIMENT.bootstrap(np.array([0, 1, 0, 1]), np.array([0, 0, 0, 0]),
                                      np.array([.8] * 4), np.array(['a', 'a', 'b', 'b']), .5, repetitions=100)
        for policy in ['no_abstention', 'locked_rule']:
            self.assertEqual(result[policy]['accepted_error_rate']['lower'], .5)
            self.assertEqual(result[policy]['accepted_error_rate']['upper'], .5)
        self.assertEqual(result['paired_difference']['accepted_error_rate']['lower'], 0)


if __name__ == '__main__':
    unittest.main()
