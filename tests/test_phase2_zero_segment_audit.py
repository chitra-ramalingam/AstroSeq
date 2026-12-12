import unittest
import numpy as np

from scripts.audit_phase2_zero_segment_resolution import valid_segments, choose
from scripts.audit_phase2_nine_host_sources import exact_product


class AuditValidityTests(unittest.TestCase):
    def test_input_validity_uses_cnn_channel_and_no_positive_range_floor(self):
        x = np.zeros((5, 512, 2), np.float32)
        x[1, :, 0] = 3  # constant nonzero is also degenerate
        x[1, :, 1] = np.arange(512)  # unused channel must not rescue it
        x[2, 255, 0] = 1e-20  # no arbitrary variability cutoff
        x[3, :, 0] = np.linspace(-1, 1, 512)
        x[4, 20, 0] = np.nan
        np.testing.assert_array_equal(valid_segments(x), [False, False, True, True, False])

    def test_high_scoring_invalid_segment_cannot_win_proposed_audit(self):
        self.assertEqual(choose([0.858, 0.80, 0.79], [False, True, True]), 1)

    def test_no_valid_segment_stays_missing(self):
        self.assertIsNone(choose([0.858], [False]))
        self.assertIsNone(choose([np.nan], [True]))
        self.assertIsNone(choose([], []))

    def test_ties_preserve_original_order(self):
        self.assertEqual(choose([0.9, 0.8, 0.8], [False, True, True]), 1)

    def test_shape_contract_rejects_short_or_padded_policy_substitution(self):
        with self.assertRaises(ValueError):
            valid_segments(np.zeros((2, 314, 2)))

    def test_exact_target_identity_rejects_unrelated_resolver_result(self):
        self.assertFalse(exact_product("ktwo246375295-c12_llc.fits", "60017806"))
        self.assertTrue(exact_product("hlsp_k2sff_k2_lightcurve_060017806-cet_kepler_v1_llc.fits", "60017806"))
        self.assertTrue(exact_product("ktwo202059377-c00_slc.fits", "202059377"))


if __name__ == "__main__":
    unittest.main()
