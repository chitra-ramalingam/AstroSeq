import json
import unittest

import pandas as pd

from scripts.design_phase2_splits import (
    ROOT, OUT, TARGET, attach_partition, make_proposal, model_matrix, validate_proposal,
)


class SplitDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = pd.read_parquet(ROOT / 'data/phase2/phase2_full1798_feature_table.parquet').set_index('epic_id', drop=False)
        cls.forced = set()
        for part in ['train', 'val', 'test']:
            cls.forced |= set(pd.read_parquet(ROOT / f'splits/seed303/meta_{part}.parquet').star_id) & set(cls.f.index)
        cls.proposal = make_proposal(cls.f, cls.forced)

    def test_input_order_does_not_change_assignments(self):
        pd.testing.assert_frame_equal(self.proposal, make_proposal(self.f.iloc[::-1], self.forced))

    def test_saved_manifest_covers_available_population_and_preserves_labels(self):
        saved = pd.read_csv(OUT / 'PROPOSAL_epic_split.csv')
        pd.testing.assert_frame_equal(saved, self.proposal)
        ledger = pd.read_csv(ROOT / 'data/phase2/phase2_v1_feature_availability.csv')
        available = set(ledger.loc[ledger.feature_available_for_phase2_v1, 'epic_id'])
        unavailable = set(ledger.loc[~ledger.feature_available_for_phase2_v1, 'epic_id'])
        self.assertEqual(len(available), 1798)
        self.assertEqual(len(unavailable), 9)
        self.assertEqual(set(saved.epic_id), available)
        self.assertFalse(set(saved.epic_id) & unavailable)
        self.assertTrue(saved.proposal_only.all())
        for col in [TARGET, 'canonical_evidence_class']:
            pd.testing.assert_series_equal(saved.set_index('epic_id')[col], self.f[col].sort_index())

    def test_saved_groups_disjoint_and_all49_training_only(self):
        saved = pd.read_csv(OUT / 'PROPOSAL_epic_split.csv')
        self.assertTrue(saved.group_id.equals(saved.epic_id.rename('group_id')))
        self.assertTrue(saved.groupby('group_id').partition.nunique().eq(1).all())
        self.assertEqual(len(self.forced), 49)
        self.assertEqual(set(pd.read_csv(OUT / 'encoder_exposure.csv').epic_id), self.forced)
        self.assertTrue(saved.set_index('epic_id').loc[sorted(self.forced), 'partition'].eq('train').all())
        validate_proposal(saved, self.f.index, self.forced)

    def test_feature_policy_is_exhaustive_disjoint_and_exact(self):
        policy = json.loads((OUT / 'feature_policy.json').read_text())
        groups = [set(policy[k]) for k in ['primary_allowlist', 'optional_embedding_allowlist', 'excluded_table_fields']]
        self.assertEqual([len(g) for g in groups], [198, 128, 156])
        self.assertEqual(set.union(*groups), set(self.f.columns))
        for i in range(3):
            for j in range(i):
                self.assertFalse(groups[i] & groups[j])

    def test_encoder_exposure_leak_fails_even_when_counts_preserved(self):
        bad = self.proposal.copy()
        epic = sorted(self.forced)[0]
        cls = self.f.at[epic, TARGET]
        other = bad.loc[(bad.partition == 'test') & (bad[TARGET] == cls), 'epic_id'].iloc[0]
        bad.loc[bad.epic_id == epic, 'partition'] = 'test'
        bad.loc[bad.epic_id == other, 'partition'] = 'train'
        with self.assertRaises(AssertionError):
            validate_proposal(bad, self.f.index, self.forced)

    def test_new_alias_group_crossing_partitions_fails(self):
        a = self.proposal.query('partition == "train"').epic_id.iloc[0]
        b = self.proposal.query('partition == "test"').epic_id.iloc[0]
        with self.assertRaises(AssertionError):
            validate_proposal(self.proposal, self.f.index, self.forced, [{a, b}])

    def test_all_observations_follow_host_and_unknown_host_fails(self):
        ids = self.proposal.epic_id.head(5).tolist() * 3
        joined = attach_partition(pd.DataFrame({'epic_id': ids, 'object': range(15)}), self.proposal)
        self.assertTrue(joined.groupby('epic_id').partition.nunique().eq(1).all())
        with self.assertRaises(AssertionError):
            attach_partition(pd.DataFrame({'epic_id': ['EPIC_unknown']}), self.proposal)

    def test_label_and_provenance_perturbation_cannot_enter_matrix(self):
        policy = json.loads((OUT / 'feature_policy.json').read_text())
        original = model_matrix(self.f, policy)
        changed = self.f.copy()
        changed[TARGET] = 'tampered'
        changed['catalogue_period_days'] = 123.0
        changed['manual_verdict'] = 'tampered'
        changed['feature_provenance'] = 'tampered'
        pd.testing.assert_frame_equal(original, model_matrix(changed, policy))


if __name__ == '__main__':
    unittest.main()
