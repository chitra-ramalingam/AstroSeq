import json
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "phase2" / "phase2_feature_generation_manifest.parquet"
REGISTRY_PATH = ROOT / "docs" / "phase2" / "phase2_period_diagnostic_registry.csv"
SUMMARY_PATH = ROOT / "docs" / "phase2" / "phase2_feature_generation_manifest_summary.json"
BATCH_PATH = ROOT / "docs" / "phase2" / "phase2_feature_generation_batch_summary.csv"


class Phase2FeatureGenerationManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = pd.read_parquet(MANIFEST_PATH)
        cls.registry = pd.read_csv(REGISTRY_PATH)
        cls.summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.batches = pd.read_csv(BATCH_PATH)

    def test_population_and_loss_counts(self) -> None:
        self.assertEqual(len(self.manifest), 1872)
        self.assertEqual(self.manifest["epic_id"].nunique(), 1872)
        self.assertEqual(int(self.manifest["physical_loss_eligible"].sum()), 1807)
        eligible = self.manifest.loc[self.manifest["physical_loss_eligible"]]
        self.assertEqual(
            eligible["model_physical_target"].value_counts().to_dict(),
            {
                "candidate_like": 1309,
                "false_positive_eb_or_variable": 328,
                "reject_as_noise_or_artifact": 170,
            },
        )

    def test_period_registry_and_search_contract(self) -> None:
        recognised = set(self.manifest.loc[self.manifest["period_diagnostics_available"], "epic_id"])
        self.assertEqual(recognised, set(self.registry["EPIC"]))
        self.assertEqual(len(recognised), 24)
        self.assertEqual(
            self.registry["artifact_form"].value_counts().to_dict(),
            {"legacy_long_form": 15, "wide_feature_table": 9},
        )
        self.assertEqual(set(self.manifest["period_search_mode"]), {"label_blind_v1"})
        self.assertFalse(self.manifest["scientific_period_available"].any())
        self.assertTrue(
            self.manifest.loc[
                self.manifest["period_diagnostics_available"], "period_diagnostics_action"
            ].eq("reuse_legacy_registered").all()
        )

    def test_cnn_reuse_contract(self) -> None:
        reused = self.manifest.loc[self.manifest["cnn_probability_available"]]
        self.assertEqual(len(reused), 268)
        self.assertTrue(reused["tensor_512_available"].all())
        self.assertTrue(reused["embedding_128_available"].all())
        self.assertEqual(
            set(reused["cnn_model_sha256"]),
            {"547e278e436d91165ccd4f18cee2562d4a9befbbf8a2de7bb06357cda88b4443"},
        )
        self.assertEqual(set(reused["embedding_layer"]), {"global_average_pooling1d_2"})

    def test_exclusions_and_primary_batches(self) -> None:
        conflicts = self.manifest.loc[self.manifest["cross_class_conflict"]]
        self.assertEqual(len(conflicts), 11)
        self.assertTrue(conflicts["overall_feature_action"].eq("quarantined").all())
        holds = self.manifest.loc[self.manifest["canonical_evidence_class"].eq("uncertain_hold")]
        self.assertEqual(len(holds), 37)
        self.assertFalse(holds["physical_loss_eligible"].any())
        primary = self.batches.loc[self.batches["batch_type"].eq("primary_mutually_exclusive")]
        self.assertEqual(int(primary["host_count"].sum()), 1872)
        overlay = self.batches.loc[self.batches["batch_id"].eq("Batch D")].iloc[0]
        self.assertEqual(int(overlay["host_count"]), 24)
        self.assertEqual(int(overlay["period_diagnostic_reuses"]), 24)
        for column in [
            "light_curve_acquisitions_or_recoveries",
            "tensor_512_generations",
            "frozen_cnn_inferences",
            "embedding_128_generations",
            "label_blind_v1_searches",
            "nominal_diagnostic_generations",
            "period_diagnostic_generations",
        ]:
            self.assertEqual(int(overlay[column]), 0)

    def test_summary_reports_concrete_blockers(self) -> None:
        distinction = self.summary["important_distinction_eligible_1807"]
        self.assertEqual(
            set(self.summary["counts"]["local_light_curve_status"]),
            {
                "local_light_curve_immediately_usable",
                "local_light_curve_exists_requires_validation_or_preprocessing",
                "light_curve_acquisition_required",
                "light_curve_unavailable_or_blocked",
            },
        )
        self.assertEqual(
            distinction["can_enter_feature_generation_immediately_with_accessible_local_K2_light_curve"]
            + distinction["require_light_curve_acquisition_or_cached_failure_recovery_first"],
            1807,
        )
        self.assertEqual(distinction["require_new_label_blind_v1_period_search"], 1807)
        self.assertEqual(distinction["completely_feature_ready_today"], 0)
        self.assertEqual(
            sum(distinction["blocked_by_exact_prerequisite"].values()),
            distinction["blocked_hosts"],
        )
        self.assertTrue(all(self.summary["integrity_checks"].values()))


if __name__ == "__main__":
    unittest.main()
