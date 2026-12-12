"""Versioned conservative split policy over saved evidence; no scientific audit/training."""
from __future__ import annotations
import argparse
import io
import json
import shutil
import sys
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.design_phase2_splits import sha, CLASSES, TARGET

OLD=ROOT/'docs/phase2/split_design_v1'
RESOLUTION=ROOT/'docs/phase2/split_blocker_resolution_v1'
OUT=ROOT/'docs/phase2/split_freeze_v1'
VERSION='phase2_conservative_shared_signal_split_v1'
PRIORITY=('train','validation','test')


def components(ids, edges):
    parent={e:e for e in ids}
    def find(e):
        while parent[e]!=e:
            parent[e]=parent[parent[e]]
            e=parent[e]
        return e
    for a,b in edges:
        assert a in parent and b in parent and a!=b
        ra,rb=find(a),find(b)
        parent[max(ra,rb)]=min(ra,rb)
    result={}
    for epic in sorted(parent):
        result.setdefault(find(epic),[]).append(epic)
    return list(result.values())


def assign(previous, edges, exposed):
    frame=previous.copy().set_index('epic_id',drop=False)
    assert frame.index.is_unique and set(exposed)<=set(frame.index)
    records=[]
    for members in components(frame.index,edges):
        counts=Counter(frame.loc[members,'partition'])
        forced=bool(set(members)&set(exposed))
        chosen='train' if forced else min(PRIORITY,key=lambda p:(len(members)-counts[p],PRIORITY.index(p)))
        group_id='suspected_component:'+members[0] if len(members)>1 else members[0]
        for epic in members:
            records.append(dict(epic_id=epic,group_id=group_id,partition=chosen,
                previous_partition=frame.at[epic,'partition'],component_size=len(members),
                component_training_only=forced,
                identity_contamination_adjudication='unresolved' if len(members)>1 else 'not_flagged_by_saved_screen',
                relationship_policy='suspected_shared_signal_precaution' if len(members)>1 else 'EPIC_minimum_group'))
    mapping=pd.DataFrame(records).set_index('epic_id')
    for col in mapping:
        frame[col]=mapping[col]
    return frame.sort_index().reset_index(drop=True)


def validate(frame,previous,edges,exposed,features):
    assert frame.epic_id.is_unique and set(frame.epic_id)==set(features.epic_id)==set(previous.epic_id)
    assert set(frame.partition)==set(PRIORITY)
    assert frame.groupby('group_id').partition.nunique().eq(1).all()
    by=frame.set_index('epic_id')
    old=previous.set_index('epic_id')
    for a,b in edges:
        assert by.at[a,'group_id']==by.at[b,'group_id']
        assert by.at[a,'partition']==by.at[b,'partition']
    assert by.loc[sorted(exposed),'partition'].eq('train').all()
    for group in components(by.index,edges):
        counts=Counter(old.loc[group,'partition'])
        expected_changes=len(group)-counts['train'] if set(group)&set(exposed) else len(group)-max(counts.values())
        actual=int((by.loc[group,'partition']!=old.loc[group,'partition']).sum())
        assert actual==expected_changes, 'not minimum assignment changes'
        if set(group)&set(exposed):
            assert by.loc[group,'partition'].eq('train').all()
    for col in [TARGET,'canonical_evidence_class','campaign']:
        pd.testing.assert_series_equal(by[col].sort_index(),features.set_index('epic_id')[col].sort_index())
    assert by.encoder_historical_overlap.equals(old.encoder_historical_overlap)


def run(freeze=False):
    if (OUT/'freeze.json').exists():
        record=json.loads((OUT/'freeze.json').read_text())
        assert all(sha(OUT/name)==digest for name,digest in record['artifact_sha256'].items())
        print('Existing immutable freeze verified; no files rewritten.')
        return
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[OLD/'PROPOSAL_epic_split.csv',OLD/'feature_policy.json',OLD/'encoder_exposure.csv',
           RESOLUTION/'alias_pair_adjudication.csv',RESOLUTION/'blocker_decision.json',
           RESOLUTION/'RESOLUTION.md',RESOLUTION/'status_publication.json',
           ROOT/'data/phase2/phase2_full1798_feature_table.parquet',
           ROOT/'data/phase2/phase2_v1_feature_availability.csv',
           ROOT/'docs/phase2/phase2_local949_generation_status.csv',
           ROOT/'models/k2_nocrop_flux_seed46_split303.best.keras']
    before={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    previous=pd.read_csv(paths[0])
    pairs=pd.read_csv(RESOLUTION/'alias_pair_adjudication.csv')
    assert len(pairs)==11
    edges=list(zip(pairs.epic_a,pairs.epic_b))
    exposed=set(pd.read_csv(OLD/'encoder_exposure.csv').epic_id)
    assert len(exposed)==49
    features=pd.read_parquet(ROOT/'data/phase2/phase2_full1798_feature_table.parquet')
    current=json.loads((ROOT/'docs/phase2/phase2_feature_population_current.json').read_text())
    assert sha(ROOT/current['feature_table'])==current['feature_table_sha256']
    assert sha(paths[-1])==current['cnn_model_sha256']
    publication=json.loads((RESOLUTION/'status_publication.json').read_text())
    assert sha(ROOT/'docs/phase2/phase2_local949_generation_status.csv')==publication['new_status_sha256']
    assert all(sha(ROOT/name)==digest for name,digest in publication['preserved_data_output_hashes'].items())
    ledger=pd.read_csv(ROOT/'data/phase2/phase2_v1_feature_availability.csv')
    assert len(ledger)==1807 and ledger.epic_id.is_unique
    assert set(ledger.loc[ledger.feature_available_for_phase2_v1,'epic_id'])==set(previous.epic_id)
    assert int((~ledger.feature_available_for_phase2_v1).sum())==9
    updated=assign(previous,edges,exposed)
    validate(updated,previous,edges,exposed,features)
    updated['split_version']=VERSION
    updated['proposal_only']=True
    updated.to_csv(OUT/'PROPOSAL_component_split.csv',index=False)
    changes=updated.loc[updated.partition!=updated.previous_partition,['epic_id','group_id',TARGET,'previous_partition','partition']]
    changes.to_csv(OUT/'assignment_changes.csv',index=False)
    updated[['epic_id','group_id','component_size','component_training_only','identity_contamination_adjudication','partition']].to_csv(OUT/'component_membership.csv',index=False)
    shutil.copyfile(OLD/'feature_policy.json',OUT/'feature_policy.json')
    policy=json.loads((OUT/'feature_policy.json').read_text())
    sets=[set(policy[k]) for k in ['primary_allowlist','optional_embedding_allowlist','excluded_table_fields']]
    assert set.union(*sets)==set(features.columns)
    assert sum(map(len,sets))==len(features.columns)
    assert [len(g) for g in sets]==[198,128,156]
    counts=pd.crosstab(updated.partition,updated[TARGET]).reindex(index=PRIORITY,columns=CLASSES,fill_value=0)
    counts['total']=counts.sum(axis=1)
    counts.to_csv(OUT/'partition_counts.csv')
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_phase2_conservative_split')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/'targeted_validation_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    assert result.wasSuccessful(),stream.getvalue()
    assert all(sha(ROOT/name)==digest for name,digest in before.items())
    rules=dict(version=VERSION,seed=20260906,randomness='none added; original seeded proposal retained',
        graph_edges='all 11 saved nearby pairs treated as suspected shared-signal links',
        identity_claim='none; separate EPIC labels and provenance retained; adjudication unresolved',
        graph_algorithm='transitive undirected connected components; isolated EPICs remain singleton groups',
        group_id='suspected_component:<lexicographically smallest EPIC> for non-singletons; EPIC for singleton',
        objective='minimize number of EPIC partition changes, independently per connected component',
        exposed_rule='any component intersecting the 49 historical CNN-overlap hosts is training-only',
        tie_break=list(PRIORITY),tie_rationale='prefer development partitions on equal minimum change cost; no class quota or model outcome used',
        prior_requirement_revision='User authorizes precautionary grouping instead of definitive astrometric adjudication before freeze',
        prior_blocker_decision='docs/phase2/split_blocker_resolution_v1/blocker_decision.json',
        unresolved_science_not_freeze_blocker_under_revised_policy=True,
        scope_limit='mitigates these 11 identified relationships only; does not certify exhaustive alias or contamination detection',
        c5_limitation='All 170 noise hosts are C5/reused-tensor/catalogue-absent; no campaign-disjoint three-class generalization claim',
        downstream_rule='Use group_id for all outer and internal folds, resampling and uncertainty estimates; each exposed component remains fit-only in internal CV')
    (OUT/'grouping_policy.json').write_text(json.dumps(rules,indent=2,sort_keys=True),encoding='utf-8')
    validation=dict(status='PASS',tests_passed=result.testsRun,eligible_hosts=len(updated),unavailable_excluded=9,
        component_count=updated.group_id.nunique(),non_singleton_components=updated.loc[updated.component_size>1,'group_id'].nunique(),
        hosts_in_non_singleton_components=int(updated.component_size.gt(1).sum()),
        assignment_changes=len(changes),minimum_possible_changes=len(changes),
        all49_exposed_training_only=True,all11_relationships_within_partitions=True,
        labels_and_provenance_preserved=True,scientific_feature_hash_unchanged=True,
        proposal_and_previous_blocker_history_preserved=True,counts=counts.to_dict(orient='index'),
        full_audit_repeated=False,new_catalogue_searches=False,models_trained=False,
        immutable_inputs_sha256=before)
    (OUT/'targeted_validation.json').write_text(json.dumps(validation,indent=2,sort_keys=True),encoding='utf-8')
    if freeze:
        frozen=updated.copy()
        frozen['proposal_only']=False
        frozen['split_status']='frozen'
        frozen.to_csv(OUT/'split_manifest.csv',index=False)
        stored=pd.read_csv(OUT/'split_manifest.csv')
        validate(stored,previous,edges,exposed,features)
        assert not stored.proposal_only.any() and stored.split_status.eq('frozen').all()
        artifacts=['split_manifest.csv','feature_policy.json','grouping_policy.json','PROPOSAL_component_split.csv',
                   'assignment_changes.csv','component_membership.csv','partition_counts.csv','targeted_validation.json','targeted_validation_tests.txt']
        record=dict(version=VERSION,state='frozen',frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            seed=20260906,counts=counts.to_dict(orient='index'),
            grouping_policy='grouping_policy.json',status_hash_blocker='resolved_by_published_metadata_reconciliation',
            astrometric_blocker='resolved_for_partition_safety_by_explicit_user_policy_revision',
            identity_contamination_adjudication='unresolved; not a confirmed stellar identity claim',
            remaining_concrete_freeze_blockers=[],historical_cnn_overlap_hosts=49,
            full_audit_repeated=False,models_trained=False,
            artifact_sha256={name:sha(OUT/name) for name in artifacts},input_sha256=before)
        (OUT/'freeze.json').write_text(json.dumps(record,indent=2,sort_keys=True),encoding='utf-8')
        assert all(sha(OUT/name)==digest for name,digest in record['artifact_sha256'].items())
    print(json.dumps(validation,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    run(parser.parse_args().freeze)
