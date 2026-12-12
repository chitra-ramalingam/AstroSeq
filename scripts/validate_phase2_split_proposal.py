"""Targeted validation of saved artifacts; does not repeat source/tensor audit."""
from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from scripts.design_phase2_splits import OUT, TARGET, counts, sha, validate_proposal


def main():
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_phase2_split_design')
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (OUT / 'targeted_validation_tests.txt').write_text(stream.getvalue(), encoding='utf-8')
    print(stream.getvalue())
    if not result.wasSuccessful():
        raise SystemExit(1)
    proposal = pd.read_csv(OUT / 'PROPOSAL_epic_split.csv')
    ledger = pd.read_csv(ROOT / 'data/phase2/phase2_v1_feature_availability.csv')
    exposure = pd.read_csv(OUT / 'encoder_exposure.csv')
    full = ROOT / 'data/phase2/phase2_full1798_feature_table.parquet'
    saved_hashes = json.loads((OUT / 'input_hashes.json').read_text())
    assert sha(full) == saved_hashes[full.relative_to(ROOT).as_posix()]
    validate_proposal(proposal, ledger.loc[ledger.feature_available_for_phase2_v1, 'epic_id'], set(exposure.epic_id))
    summary = dict(
        status='PASS', full_audit_repeated=False, tests_passed=result.testsRun,
        eligible_available_hosts=1798, intended_eligible_hosts=1807, unavailable_excluded=9,
        population_coverage_complete=True, host_groups_disjoint=True,
        historical_cnn_overlap_hosts=49, historical_cnn_overlap_training_only=True,
        counts=counts(proposal, 'partition').to_dict(orient='index'),
        feature_allowlist_primary_count=198, optional_embedding_count=128, excluded_table_field_count=156,
        feature_table_matches_saved_audit_hash=True,
        saved_full_audit='audit_summary.json', saved_protected_verification='protected_verification.json',
        stale_status_hashes_from_saved_audit=470,
        blockers=['Versioned reconciliation of 470 stale tensor hashes before freeze/training',
                  'Decide whether astrometric/source-ID alias crossmatch is required before freeze'],
        scientific_limitation='All 170 noise hosts are C5, reused tensor, and catalogue absent; campaign-disjoint three-class evaluation is infeasible',
        proposal_only=True, split_frozen=False, training_performed=False,
        artifact_sha256={name:sha(OUT / name) for name in ['PROPOSAL_epic_split.csv', 'feature_policy.json', 'SPLIT_DESIGN.md']},
    )
    (OUT / 'targeted_validation.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
