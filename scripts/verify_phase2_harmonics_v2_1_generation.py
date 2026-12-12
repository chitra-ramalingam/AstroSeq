"""Final label-blind structural checks, never light curves or model metrics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from generate_phase2_harmonics_v2_1_frozen import OUT,ASSESSED,OLD,ROOT,verify_freeze,verify_assessment,sha,dump,EXPECTED,ROLES,CFG,canonical


def main():
    freeze=verify_freeze();assessment=verify_assessment()
    hosts=json.loads((OUT/'input_manifest.json').read_text())['hosts']
    selected={(h['partition'],h['epic_id']):h for h in hosts}
    old=pd.read_parquet(ASSESSED/'training_measurements.parquet')
    olddraws=pd.read_parquet(ASSESSED/'training_geometry_draws.parquet')
    oldsources={h['epic_id']:h for h in json.loads((OLD/'training_source_manifest.json').read_text())['inputs']}
    reuse_audit=[]
    checks={};statistics={};assignments={}
    for partition,n in EXPECTED.items():
        m=pd.read_parquet(OUT/(partition+'_measurements.parquet'))
        g=pd.read_parquet(OUT/(partition+'_geometry_draws.parquet'))
        c=pd.read_parquet(OUT/(partition+'_coverage.parquet'))
        checks[partition+'_all_hosts']=len(m)==n*3 and m.epic_id.nunique()==n and set(m.epic_id)=={eid for part,eid in selected if part==partition}
        checks[partition+'_three_unique_roles']=not m.duplicated(['epic_id','period_role']).any() and m.groupby('epic_id').period_role.nunique().eq(3).all()
        checks[partition+'_draws_retained']=len(g)==n*3*24 and not g.duplicated(['epic_id','period_role','repeat','fold','event']).any()
        checks[partition+'_exact_freeze']=m.contract_sha256.eq(freeze['contract_sha256']).all() and g.contract_sha256.eq(freeze['contract_sha256']).all()
        checks[partition+'_supplied_periods']=True
        for r in m.itertuples():
            p=selected[(partition,r.epic_id)]['periods'][r.period_role]
            if p is None:checks[partition+'_supplied_periods'] &= pd.isna(r.period_days)
            else:checks[partition+'_supplied_periods'] &= float(p).hex()==float(r.period_days).hex()
        complete=m.generation_status.eq('completed')
        checks[partition+'_failures_not_filled']=m.loc[~complete,['primary_depth','secondary_depth']].isna().all().all() and m.loc[~complete,'failure_reason'].notna().all()
        good=g.usable.fillna(False).astype(bool)
        checks[partition+'_three_block_draw_support']=((g.loc[good,'n_independent_blocks']>=3)&(g.loc[good,'n_fit_event_blocks']>=3)).all()
        checks[partition+'_unusable_held_depth_nan']=g.loc[~good,'held_depth'].isna().all()
        checks[partition+'_explicit_unusable_reasons']=g.loc[~good,'reason'].fillna('').ne('').all()
        checks[partition+'_no_validation_reuse']=partition!='validation' or not m.reused.any()
        checks[partition+'_support_gates']=True
        for event in ['primary','secondary']:
            finite=m[event+'_depth'].notna()
            checks[partition+'_support_gates'] &= ((m.loc[finite,event+'_n_usable_draws']>=CFG.min_usable_draws)&(m.loc[finite,event+'_n_independent_blocks']>=3)&m.loc[finite,event+'_geometry_status'].eq('stable_crossfit')).all()
        checks[partition+'_disjoint_blocks']=True;checks[partition+'_shared_assignments']=True
        for r in g.itertuples():
            fit=set(json.loads(r.fit_blocks));held=set(json.loads(r.excluded_blocks))
            checks[partition+'_disjoint_blocks'] &= not bool(fit&held) and set(json.loads(r.held_blocks))<=held
            for block in fit|held:
                key=(r.group_id,r.repeat,r.fold,block);value=block in held
                checks[partition+'_shared_assignments'] &= key not in assignments or assignments[key]==value
                assignments[key]=value
        reused=m[m.reused]
        checks[partition+'_reused_values_exact']=True
        for eid,rows in reused.groupby('epic_id'):
            host=selected[(partition,eid)];prior=oldsources[eid]
            assert host['group_id']==prior['group_id']
            assert {canonical(s['path']):s['sha256'] for s in prior['inputs']}=={s['path']:s['sha256'] for s in host['inputs']}
            original=old[old.epic_id.eq(eid)].sort_values('period_role').reset_index(drop=True)
            candidate=rows[old.columns].sort_values('period_role').reset_index(drop=True)
            pd.testing.assert_frame_equal(original,candidate,check_dtype=False,check_exact=True)
            original=olddraws[olddraws.epic_id.eq(eid)].sort_values(['period_role','repeat','fold','event']).reset_index(drop=True)
            candidate=g[g.epic_id.eq(eid)][olddraws.columns].sort_values(['period_role','repeat','fold','event']).reset_index(drop=True)
            pd.testing.assert_frame_equal(original,candidate,check_dtype=False,check_exact=True)
        if partition=='train':
            for eid,prior in oldsources.items():
                host=selected[(partition,eid)];why=[]
                if host['group_id']!=prior['group_id']:why.append('group_mismatch')
                if {canonical(s['path']):s['sha256'] for s in prior['inputs']}!={s['path']:s['sha256'] for s in host['inputs']}:why.append('source_identity_mismatch')
                earlier=old[old.epic_id.eq(eid)].set_index('period_role')
                if any(float(earlier.loc[role,'period_days']).hex()!=float(host['periods'][role]).hex() for role,_ in ROLES):why.append('period_not_bitwise_equal')
                reused_host=bool(m[m.epic_id.eq(eid)].reused.all())
                assert not reused_host or not why
                reuse_audit.append(dict(epic_id=eid,reused=reused_host,reason='|'.join(why) or 'exact_contract_and_input_match'))
        checks[partition+'_coverage_in_range']=all(c[col].dropna().between(0,1).all() for col in ['coverage','left_coverage','right_coverage'])
        statistics[partition]=dict(hosts=int(m.epic_id.nunique()),harmonic_rows=len(m),geometry_draws=len(g),coverage_rows=len(c),
            reused_hosts=int(reused.epic_id.nunique()),algorithm_completed=int(complete.sum()),runtime_failures=int(m.generation_status.eq('runtime_failure').sum()),
            input_failures=int(m.generation_status.eq('input_failure').sum()),scientific_input_failures=int(m.generation_status.eq('scientific_input_failure').sum()),
            coverage_runtime_failures=int(m.coverage_status.eq('runtime_failure').sum()),
            hosts_with_primary=int(m.loc[m.primary_depth.notna(),'epic_id'].nunique()),hosts_with_secondary_depth=int(m.loc[m.secondary_depth.notna(),'epic_id'].nunique()))
    tests=json.loads((OUT/'focused_test_result.json').read_text())
    checks['focused_tests_pass']=tests['successful']
    checks['original_assessed_artifacts_unchanged']=assessment['verified_assessment_files']==35
    hashes=json.loads((OUT/'artifact_hashes.json').read_text())
    checks['delivered_hashes_match']=all(sha(OUT/p)==h for p,h in hashes.items())
    result=dict(checks=checks,all_passed=all(checks.values()),statistics=statistics,tests=tests,reuse_audit=reuse_audit,
                contract_sha256=freeze['contract_sha256'],freeze_record_sha256=sha(OUT/'freeze/measurement_freeze.json'),
                supplemental_verifier_sha256=sha(__file__))
    dump(OUT/'final_verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['checks','reuse_audit']},indent=2))
    assert result['all_passed'],[k for k,v in checks.items() if not v]


if __name__=='__main__':main()
