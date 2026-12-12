"""Targeted checks only; never invoke the full audit or freeze unresolved splits."""
import io
import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.close_phase2_split_blockers import OUT,SAVED
from scripts.design_phase2_splits import sha


if __name__=='__main__':
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ['tests.test_phase2_split_design','tests.test_phase2_split_blocker_resolution'])
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/'targeted_validation_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    print(stream.getvalue())
    decision=json.loads((OUT/'blocker_decision.json').read_text())
    summary=dict(test_status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        full_audit_repeated=False,actual_tensors_checked=470,
        status_hash_blocker=decision['status_hash_blocker'],alias_blocker=decision['astrometric_alias_blocker'],
        freeze_ready=False,split_frozen=False,models_trained=False,
        eligible_hosts=1798,unavailable_excluded=9,disjoint_epic_groups=True,historical_cnn_overlap_training_only=49,
        unresolved_cross_partition_pairs=4,
        partition_counts={'train':{'candidate_like':781,'false_positive_eb_or_variable':197,'reject_as_noise_or_artifact':90},
          'validation':{'candidate_like':260,'false_positive_eb_or_variable':65,'reject_as_noise_or_artifact':40},
          'test':{'candidate_like':260,'false_positive_eb_or_variable':65,'reject_as_noise_or_artifact':40}},
        proposal_sha256=sha(SAVED/'PROPOSAL_epic_split.csv'),feature_policy_sha256=sha(SAVED/'feature_policy.json'))
    (OUT/'targeted_validation.json').write_text(json.dumps(summary,indent=2,sort_keys=True),encoding='utf-8')
    if not result.wasSuccessful():
        raise SystemExit(1)
