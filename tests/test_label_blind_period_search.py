from __future__ import annotations

import inspect
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

import scripts.refresh_gatevetter_unseen_full_validation as refresh


class LabelBlindPeriodSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = pd.DataFrame({"t_mid": [1.0, 3.0, 5.0, 7.0]})
        self.light_curve = {
            "time": np.arange(20, dtype=float),
            "resid": np.zeros(20, dtype=float),
        }
        self.event_candidates = pd.DataFrame({"period_days": [2.0, 4.0]})
        self.bls_candidates = pd.DataFrame({"period_days": [2.02, 6.0]})

    @staticmethod
    def support_at(_events: pd.DataFrame, period: float) -> tuple[int, float]:
        return {2.0: (6, 0.1), 2.02: (5, 0.1), 4.0: (3, 0.2), 6.0: (2, 0.3)}[period]

    @staticmethod
    def bls_at(_light_curve: dict[str, object], period: float) -> dict[str, float]:
        return {
            "bls_power": {2.0: 10.0, 2.02: 9.0, 4.0: 4.0, 6.0: 2.0}[period],
            "bls_duration_days": 0.1,
            "bls_transit_time": 0.2,
        }

    def test_interface_excludes_row_labels_and_catalogue_periods(self) -> None:
        parameters = list(inspect.signature(refresh.period_confirmation_label_blind_v1).parameters)
        self.assertEqual(parameters, ["events", "lc"])

    def test_cli_defaults_to_label_blind_mode(self) -> None:
        with patch.object(sys, "argv", ["refresh_gatevetter_unseen_full_validation.py"]):
            self.assertEqual(
                refresh.parse_args().period_search_mode,
                refresh.LABEL_BLIND_PERIOD_SEARCH_MODE,
            )

    def test_labels_saved_periods_and_catalogue_periods_cannot_change_result(self) -> None:
        positive_metadata = pd.Series({
            "label": "confirmed_planet",
            "best_period_days": 17.5,
            "catalogue_period_days": 17.6,
            "NASA_disposition": "CONFIRMED",
        })
        negative_metadata = pd.Series({
            "label": "reject_as_noise_or_artifact",
            "best_period_days": 0.75,
            "catalogue_period_days": 31.0,
            "NASA_disposition": "FALSE POSITIVE",
        })
        with (
            patch.object(refresh, "event_candidates", return_value=self.event_candidates),
            patch.object(refresh, "bls_candidates", return_value=self.bls_candidates),
            patch.object(refresh, "support_at", side_effect=self.support_at),
            patch.object(refresh, "bls_at", side_effect=self.bls_at),
        ):
            report_a, candidates_a = refresh.period_confirmation_for_mode(
                positive_metadata,
                self.events,
                self.light_curve,
                refresh.LABEL_BLIND_PERIOD_SEARCH_MODE,
            )
            report_b, candidates_b = refresh.period_confirmation_for_mode(
                negative_metadata,
                self.events,
                self.light_curve,
                refresh.LABEL_BLIND_PERIOD_SEARCH_MODE,
            )
        self.assertEqual(report_a, report_b)
        assert_frame_equal(candidates_a, candidates_b)
        self.assertEqual(report_a["validation_period_days"], 2.0)
        self.assertNotIn("saved_period_match", candidates_a.columns)
        self.assertEqual(
            set(candidates_a["candidate_origin"]),
            {"event_period_search", "bls_period_search"},
        )
        self.assertFalse(any("saved" in key or "catalogue" in key for key in report_a))

    def test_catalogue_period_is_not_used_as_fallback_when_search_is_empty(self) -> None:
        metadata = pd.Series({
            "best_period_days": 8.0,
            "catalogue_period_days": 7.0,
            "label": "candidate_like",
        })
        with (
            patch.object(refresh, "event_candidates", return_value=pd.DataFrame()),
            patch.object(refresh, "bls_candidates", return_value=pd.DataFrame()),
        ):
            report, candidates = refresh.period_confirmation_for_mode(
                metadata,
                self.events,
                self.light_curve,
                refresh.LABEL_BLIND_PERIOD_SEARCH_MODE,
            )
        self.assertTrue(candidates.empty)
        self.assertTrue(np.isnan(report["validation_period_days"]))
        self.assertEqual(report["validation_period_source"], "missing_period")
        self.assertEqual(report["candidate_period_count"], 0)


if __name__ == "__main__":
    unittest.main()
