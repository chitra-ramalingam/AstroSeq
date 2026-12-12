import unittest
import numpy as np

from src.Classifiers.K2.K2_FrozenCnnAggregation import input_validity_mask, select_host_segment


class FrozenAggregationTests(unittest.TestCase):
    def test_missing_input_zero_excluded_but_finite_flat_and_clipped_retained(self):
        x = np.zeros((5, 512, 2), np.float32)
        x[2, :, 0] = -10
        x[3, 20, 0] = 1e-20
        x[4, :, 0] = 3
        np.testing.assert_array_equal(input_validity_mask(x, [0, 1, np.nan, np.nan, np.nan]),
                                      [False, True, True, True, True])

    def test_zero_window_without_source_proof_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "source evidence"):
            input_validity_mask(np.zeros((1, 512, 1)), [np.nan])

    def test_same_index_for_probability_and_embedding_and_stable_ties(self):
        embedding = np.arange(3*128).reshape(3, 128)
        self.assertEqual(select_host_segment([0.858, 0.8, 0.8], embedding, [False, True, True]), 1)
        self.assertEqual(select_host_segment([0.858, 0.8, 0.8], embedding, [True, True, True]), 0)

    def test_no_valid_window_is_explicitly_missing(self):
        self.assertIsNone(select_host_segment([0.858], np.zeros((1, 128)), [False]))
        self.assertIsNone(select_host_segment([], np.empty((0, 128)), []))

    def test_nonfinite_and_shape_failures_are_not_silently_masked(self):
        with self.assertRaises(ValueError):
            input_validity_mask(np.full((1, 512, 1), np.nan), [0])
        with self.assertRaises(ValueError):
            input_validity_mask(np.zeros((1, 314, 1)), [0])
        with self.assertRaises(ValueError):
            select_host_segment([np.nan], np.zeros((1, 128)), [False])
        with self.assertRaises(ValueError):
            select_host_segment([0.8], np.zeros((2, 128)), [True])


if __name__ == "__main__":
    unittest.main()
