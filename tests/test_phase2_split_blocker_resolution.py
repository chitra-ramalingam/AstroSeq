import csv
import json
import unittest
import numpy as np
import pandas as pd

from scripts.close_phase2_split_blockers import ROOT, OUT, SAVED, STATUS
from scripts.design_phase2_splits import sha, numeric_sha


class BlockerResolutionTests(unittest.TestCase):
    def test_only_470_status_hash_cells_changed_and_history_preserved(self):
        record=json.loads((OUT/'status_publication.json').read_text())
        backup=OUT/record['historical_backup']
        self.assertEqual(sha(backup),record['old_status_sha256'])
        self.assertEqual(sha(STATUS),record['new_status_sha256'])
        with backup.open(newline='',encoding='utf-8') as stream:
            old=list(csv.DictReader(stream))
        with STATUS.open(newline='',encoding='utf-8') as stream:
            new=list(csv.DictReader(stream))
        self.assertEqual(len(old),949)
        self.assertEqual(len(new),949)
        ledger=pd.read_csv(OUT/'tensor_hash_reconciliation.csv').set_index('epic_id')
        changed={(a['epic_id'],key) for a,b in zip(old,new) for key in a if a[key]!=b[key]}
        self.assertEqual(changed,{(e,'tensor_sha256') for e in ledger.index})
        self.assertEqual(len(changed),470)
        for row in old:
            if row['epic_id'] in ledger.index:
                self.assertEqual(row['tensor_sha256'],ledger.at[row['epic_id'],'historical_status_tensor_sha256'])

    def test_reconciled_hashes_match_actual_tensors_and_both_repair_records(self):
        ledger=pd.read_csv(OUT/'tensor_hash_reconciliation.csv').set_index('epic_id')
        repaired=pd.read_csv(ROOT/'docs/phase2/phase2_generated470_repair_status.csv').set_index('epic_id')
        protected=json.loads((ROOT/'docs/phase2/valid_input_aggregation_v1/protected_hashes.json').read_text())
        status=pd.read_csv(STATUS).set_index('epic_id')
        for epic,row in ledger.iterrows():
            path=ROOT/row.tensor_path
            self.assertEqual(sha(path),row.tensor_file_sha256)
            self.assertEqual(row.tensor_file_sha256,protected[row.tensor_path])
            with np.load(path,allow_pickle=False) as bundle:
                digest=numeric_sha(bundle['tensor'])
            self.assertEqual(digest,row.current_tensor_sha256)
            self.assertEqual(digest,repaired.at[epic,'tensor_sha256_numeric_bytes'])
            self.assertEqual(digest,status.at[epic,'tensor_sha256'])

    def test_features_weights_and_saved_proposal_unchanged(self):
        record=json.loads((OUT/'status_publication.json').read_text())
        for name,digest in record['preserved_data_output_hashes'].items():
            self.assertEqual(sha(ROOT/name),digest)
        saved=json.loads((SAVED/'targeted_validation.json').read_text())
        for name in ['PROPOSAL_epic_split.csv','feature_policy.json']:
            self.assertEqual(sha(SAVED/name),saved['artifact_sha256'][name])
        self.assertEqual(sha(ROOT/'models/k2_nocrop_flux_seed46_split303.best.keras'),
                         '547e278e436d91165ccd4f18cee2562d4a9befbbf8a2de7bb06357cda88b4443')

    def test_unresolved_astrometry_explicitly_blocks_freeze(self):
        decision=json.loads((OUT/'blocker_decision.json').read_text())
        pairs=pd.read_csv(OUT/'alias_pair_adjudication.csv')
        coords=pd.read_csv(OUT/'coordinate_evidence.csv')
        proposal=pd.read_csv(SAVED/'PROPOSAL_epic_split.csv').set_index('epic_id')
        self.assertEqual(set(coords.epic_id),set(proposal.index))
        self.assertEqual(len(pairs),11)
        for row in pairs.itertuples():
            self.assertEqual(row.crosses_proposal_partitions,proposal.at[row.epic_a,'partition']!=proposal.at[row.epic_b,'partition'])
            self.assertFalse(row.confirmed_same_star_alias)
            self.assertTrue(row.missing_evidence)
        self.assertEqual(int(pairs.crosses_proposal_partitions.sum()),4)
        self.assertFalse(decision['freeze_ready'])
        self.assertFalse(decision['split_frozen'])
        self.assertFalse(decision['models_trained'])


if __name__=='__main__':
    unittest.main()
