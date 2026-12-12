from __future__ import annotations

import unittest

import pandas as pd

from scripts.apply_phase2_pre_feature_blocker_fixes import apply_eligibility_corrections


class Phase2PreFeatureBlockerFixTests(unittest.TestCase):
    def test_only_ten_decisive_manual_negatives_are_promoted(self) -> None:
        decisive = [f"EPIC_{211000000 + index}" for index in range(14)]
        weak = [f"EPIC_{212000000 + index}" for index in range(14)]
        inventory_rows = []
        deep_rows = []
        for index, epic in enumerate(decisive):
            label = "false_positive_eb_or_variable" if index < 11 else "reject_as_noise_or_artifact"
            eligible = index >= 10
            inventory_rows.append({
                "epic_id": epic,
                "current_final_label": label,
                "physical_loss_eligible": str(eligible).lower(),
                "safe_for_supervised_training": str(eligible).lower(),
                "validation_or_traceability_only": str(not eligible).lower(),
                "training_role": "",
                "label_source": "gatevetter_v0_2_deep_review_manual_decisions.csv",
                "ambiguity_status": "uncertain_or_conflicting" if index < 10 else "none_seen",
                "duplicate_conflicting_labels": "old_hold | decisive_negative",
                "all_label_evidence": "old=hold || deep=negative",
                "original_evidence_preserved": "",
                "correction_record": "",
                "possible_leakage_concerns": "existing concern",
            })
            deep_rows.append({"epic_id": epic, "final_label": label})
        for epic in weak:
            inventory_rows.append({
                "epic_id": epic,
                "current_final_label": "reject_as_noise_or_artifact",
                "physical_loss_eligible": "false",
                "safe_for_supervised_training": "false",
                "validation_or_traceability_only": "false",
                "training_role": "",
                "label_source": "training_labels_v3.csv",
                "ambiguity_status": "none_seen",
                "duplicate_conflicting_labels": "",
                "all_label_evidence": "training_labels_v3=noise_or_artifact",
                "original_evidence_preserved": "",
                "correction_record": "",
                "possible_leakage_concerns": "",
            })
        inventory = pd.DataFrame(inventory_rows)
        deep = pd.DataFrame(deep_rows)
        corrected, corrections = apply_eligibility_corrections(inventory, deep)

        self.assertEqual(len(corrections), 10)
        corrected = corrected.set_index("epic_id")
        self.assertTrue(corrected.loc[decisive, "physical_loss_eligible"].map(lambda v: v == "true").all())
        self.assertFalse(corrected.loc[weak, "physical_loss_eligible"].map(lambda v: v == "true").any())
        self.assertEqual(
            corrected.loc[decisive, "duplicate_conflicting_labels"].tolist(),
            inventory.set_index("epic_id").loc[decisive, "duplicate_conflicting_labels"].tolist(),
        )
        self.assertEqual(
            corrected.loc[decisive, "all_label_evidence"].tolist(),
            inventory.set_index("epic_id").loc[decisive, "all_label_evidence"].tolist(),
        )


if __name__ == "__main__":
    unittest.main()
