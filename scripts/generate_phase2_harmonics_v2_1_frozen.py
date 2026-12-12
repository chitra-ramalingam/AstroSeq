"""Freeze/replay exact 2.1.0 on authorized train/validation inputs. No models.

New orchestration only: the assessed measurement and preprocessing code is never
edited. CSV projections retain only membership or input-path/hash fields; Parquet
projection/filter retains only authorized IDs and supplied period columns.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import csv
import json
import hashlib
import os
import time
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import astropy
import pyarrow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.Classifiers.K2.ExperimentalV2.harmonic_measurements import Config, epoch_measurements
from src.Classifiers.K2.ExperimentalV2.crossfit import measure_crossfit
from scripts.prototype_phase2_harmonics_v2 import load_training_lc

OLD = ROOT/'experiments/phase2/harmonic_measurements_v2_0_0_training'
ASSESSED = OLD/'crossfit'
OUT = ROOT/'experiments/phase2/harmonic_measurements_v2_1_0_frozen_train_validation'
FREEZE = OUT/'freeze'
PROTOCOL_SHA = '8514f8c81b40167de0fd14af452fd118fc47ba4b0d304b84b7d91ed8d54f8518'
EXPECTED = {'train': 1071, 'validation': 364}
ROLES = [('p_half', .5), ('p', 1.), ('2p', 2.)]
CFG = Config()
CODE = ['src/Classifiers/K2/ExperimentalV2/crossfit.py',
        'src/Classifiers/K2/ExperimentalV2/harmonic_measurements.py',
        'src/Classifiers/K2/Systematics/K2_SNR.py', 'scripts/prototype_phase2_harmonics_v2.py']
POLICIES = ['docs/phase2/split_freeze_v1/split_manifest.csv', 'docs/phase2/split_freeze_v1/feature_policy.json']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)): return value.item()
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(clean(value), sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def object_sha(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def csv_projection(path, columns, filter_column, allowed):
    """Never form dictionaries of labels/predictions or retain rejected records."""
    rows = []
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.reader(stream); header = next(reader)
        select = {c: header.index(c) for c in columns}; predicate = header.index(filter_column)
        for values in reader:
            if values[predicate] in allowed:
                rows.append({c: values[i] for c, i in select.items()})
    return rows


def verify_assessment():
    manifest = json.loads((ASSESSED/'artifact_hashes.json').read_text())
    for p, expected in manifest.items():
        if sha(ROOT/p) != expected: raise RuntimeError('assessment_hash_mismatch: '+p)
    commitment = json.loads((ASSESSED/'protocol_commitment.json').read_text())
    assert commitment['protocol.json'] == PROTOCOL_SHA == sha(ASSESSED/'protocol.json')
    for p, expected in commitment.items(): assert sha(ASSESSED/p) == expected
    acceptance = json.loads((ASSESSED/'acceptance_results.json').read_text())
    assert acceptance['freeze_ready'] and all(c['passed'] for c in acceptance['checks'])
    assert acceptance['protocol_sha256'] == PROTOCOL_SHA
    replay = json.loads((ASSESSED/'reproduction_check.json').read_text())
    assert replay['identical'] and replay['first'] == replay['second']
    for p, expected in replay['second'].items(): assert sha(ASSESSED/p) == expected
    config = json.loads((ASSESSED/'configuration.json').read_text())
    for key, value in asdict(CFG).items():
        if key != 'version': assert config[key] == clean(value), key
    assert config['version'] == '2.1.0-experimental'
    assert sha(OLD/'proposed_configuration.json') == sha(ASSESSED/'configuration.json')
    assert json.loads((ASSESSED/'focused_test_result.json').read_text())['successful']
    previous = json.loads((OLD/'artifact_hashes.json').read_text())['source_sha256']
    for p in POLICIES: assert sha(ROOT/p) == previous[p.replace('/', '\\')], 'existing policy changed'
    return {'verified_assessment_files': len(manifest), 'assessment_manifest_sha256': sha(ASSESSED/'artifact_hashes.json'),
            'acceptance_checks_passed': len(acceptance['checks']), 'replay_identical': True}


def prepare():
    evidence = verify_assessment()
    if OUT.exists(): raise RuntimeError('new_freeze_destination_already_exists')
    FREEZE.mkdir(parents=True)
    copies = {'configuration.json': ASSESSED/'configuration.json', 'protocol.json': ASSESSED/'protocol.json',
              'protocol_commitment.json': ASSESSED/'protocol_commitment.json',
              'acceptance_results.json': ASSESSED/'acceptance_results.json',
              'reproduction_check.json': ASSESSED/'reproduction_check.json',
              'MEASUREMENT_CONTRACT.md': OLD/'MEASUREMENT_CONTRACT.md',
              'FREEZE_ASSESSMENT.md': OLD/'FREEZE_ASSESSMENT.md'}
    for name, path in copies.items(): (FREEZE/name).write_bytes(path.read_bytes())
    code_hashes = {p: sha(ROOT/p) for p in CODE}
    for p in CODE:
        dest = FREEZE/'code'/p; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes((ROOT/p).read_bytes())
    identity = dict(version='2.1.0-experimental', code_sha256=code_hashes,
                    configuration_sha256=sha(FREEZE/'configuration.json'), protocol_sha256=PROTOCOL_SHA,
                    contract_sha256=sha(FREEZE/'MEASUREMENT_CONTRACT.md'))
    record = dict(freeze_version='measurement-freeze-2.1.0-20260914', status='frozen_experimental_measurement',
                  created_utc=datetime.now(timezone.utc).isoformat(), contract_identity=identity,
                  contract_sha256=object_sha(identity), evidence=evidence,
                  frozen_copies_sha256={name:sha(FREEZE/name) for name in copies},
                  preserved_scientific_artifacts_sha256={p:sha(ROOT/p) for p in POLICIES},
                  generation_code_sha256=sha(__file__),
                  runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,astropy=astropy.__version__,pyarrow=pyarrow.__version__),
                  expected_hosts=EXPECTED,period_policy='Existing label-blind scientific P times 0.5,1,2; no search or replacement. Scientific P previously estimated from full host.',
                  access='Only train/validation membership, input paths/hashes and supplied periods; no test light curves, labels, predictions or model metrics.',
                  execution_policy='Retain every host and all three roles. Never retry scientific abstentions with altered gates. Catch input/runtime failures as explicit rows. Checkpoints bind inputs and freeze hash.',
                  coverage_policy='Supplemental coverage replay calls the frozen epoch_measurements on each saved geometry and its exact fit/excluded blocks. It cannot alter measurement outputs.',
                  reuse_policy='Training only: exact assessed code/config/contract/protocol identity plus exact canonical source paths, file hashes, group ID and bitwise-equal supplied harmonic periods.',
                  no_training=True)
    dump(FREEZE/'measurement_freeze.json', record)
    dump(FREEZE/'freeze_checksum.json', {'measurement_freeze.json':sha(FREEZE/'measurement_freeze.json')})
    print('FROZEN', record['contract_sha256'], flush=True)


def verify_freeze():
    record = json.loads((FREEZE/'measurement_freeze.json').read_text())
    assert sha(FREEZE/'measurement_freeze.json') == json.loads((FREEZE/'freeze_checksum.json').read_text())['measurement_freeze.json']
    assert object_sha(record['contract_identity']) == record['contract_sha256']
    assert record['generation_code_sha256'] == sha(__file__), 'generation wrapper changed after freeze'
    for p, h in record['contract_identity']['code_sha256'].items():
        assert sha(ROOT/p) == h == sha(FREEZE/'code'/p), p
    for p, h in record['frozen_copies_sha256'].items(): assert sha(FREEZE/p) == h, p
    for p, h in record['preserved_scientific_artifacts_sha256'].items(): assert sha(ROOT/p) == h, p
    for k,v in record['runtime'].items():
        actual={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'astropy':astropy.__version__,'pyarrow':pyarrow.__version__}[k]
        assert v==actual, 'runtime_changed: '+k
    return record


def canonical(path):
    p=Path(path)
    return str((p if p.is_absolute() else ROOT/p).resolve())


def input_manifest():
    record = verify_freeze()
    if (OUT/'input_manifest.json').exists(): raise RuntimeError('input_manifest_already_committed')
    membership = csv_projection(ROOT/POLICIES[0], ['epic_id','group_id','partition'], 'partition', set(EXPECTED))
    frame = pd.DataFrame(membership).sort_values(['partition','epic_id'])
    assert frame.groupby('partition').size().to_dict() == EXPECTED
    assert frame.epic_id.is_unique and frame.groupby('group_id').partition.nunique().max()==1
    ids=set(frame.epic_id)
    columns=['epic_id','validation_period_days']+[role+'_period_days' for role,_ in ROLES]
    periods=pd.read_parquet(ROOT/'data/phase2/phase2_full1798_feature_table.parquet',columns=columns,filters=[('epic_id','in',sorted(ids))])
    assert set(periods.epic_id)<=ids and periods.epic_id.is_unique
    frame=frame.merge(periods,on='epic_id',how='left',validate='one_to_one')
    paths={}
    for cohort in ['local949','remaining858']:
        selected=csv_projection(ROOT/f'docs/phase2/phase2_{cohort}_generation_status.csv',
            ['epic_id','input_light_curve_path','input_light_curve_sha256'],'epic_id',ids)
        for row in selected:
            if row['epic_id'] in paths: assert paths[row['epic_id']]==row, 'conflicting_source_manifest'
            paths[row['epic_id']]=row
    records=[]
    for host in frame.to_dict('records'):
        source=paths.get(host['epic_id']);inputs=[];reason=''
        try:
            if source is None:raise ValueError('missing_source_manifest')
            declared=json.loads(source['input_light_curve_sha256'])
            declared={canonical(p):h for p,h in declared.items()}
            for path in sorted({canonical(p) for p in json.loads(source['input_light_curve_path'])}):
                if path not in declared:raise ValueError('missing_declared_source_hash')
                inputs.append({'path':path,'sha256':declared[path]})
            if not inputs:raise ValueError('no_source_paths')
        except (ValueError,TypeError,KeyError) as exc:reason=str(exc)
        p=host['validation_period_days']
        host['periods']={role:float(p*mult) for role,mult in ROLES}
        if np.isfinite(p) and p>0:
            for role,mult in ROLES:
                if not np.isclose(p*mult,host[role+'_period_days'],rtol=1e-12,atol=0,equal_nan=False):reason='inconsistent_supplied_harmonic_periods'
        host.update(inputs=inputs,input_manifest_reason=reason,contract_sha256=record['contract_sha256'])
        host=clean(host);host['input_identity_sha256']=object_sha(host);records.append(host)
    dump(OUT/'input_manifest.json',{'contract_sha256':record['contract_sha256'],'hosts':records})
    frame.to_csv(OUT/'supplied_periods_train_validation.csv',index=False,float_format='%.17g')
    dump(OUT/'input_commitment.json',{'input_manifest.json':sha(OUT/'input_manifest.json'),'supplied_periods_train_validation.csv':sha(OUT/'supplied_periods_train_validation.csv')})
    print('INPUTS',len(records),frame.groupby('partition').size().to_dict(),flush=True)


def supplemental_coverage(t,y,period,group,draws):
    blocks=np.floor(t/CFG.block_days).astype(np.int64);rows=[]
    for d in draws.to_dict('records'):
        other=draws[(draws['repeat']==d['repeat'])&(draws.fold==d['fold'])&draws.event.ne(d['event'])].iloc[0]
        for split,field in [('fit','fit_blocks'),('held','excluded_blocks')]:
            row=dict(repeat=d['repeat'],fold=d['fold'],event=d['event'],subset=split,
                     n_expected_epochs=np.nan,n_usable_epochs=np.nan,coverage=np.nan,left_coverage=np.nan,right_coverage=np.nan,
                     n_event_cadences=np.nan,n_left_cadences=np.nan,n_right_cadences=np.nan,epoch_failure_counts_json='{}',reason=d['reason'])
            if d['detected']:
                mask=np.isin(blocks,json.loads(d[field]))
                ep=epoch_measurements(t[mask],y[mask],period,d['center_phase'],d['width_days'],group,CFG,
                    other=(other.center_phase,other.width_days) if other.detected else None)
                row.update(n_expected_epochs=len(ep),n_usable_epochs=int(ep.usable.sum()),
                           coverage=float(ep.coverage.mean()) if len(ep) else np.nan,
                           left_coverage=float(ep.left_coverage.mean()) if len(ep) else np.nan,
                           right_coverage=float(ep.right_coverage.mean()) if len(ep) else np.nan,
                           n_event_cadences=int(ep.occupied_cadences.sum()),n_left_cadences=int(ep.left_cadences.sum()),n_right_cadences=int(ep.right_cadences.sum()),
                           epoch_failure_counts_json=json.dumps(ep.failure_reason.value_counts().to_dict(),sort_keys=True),
                           reason='' if len(ep) else 'no_predicted_epochs')
            rows.append(row)
    return pd.DataFrame(rows)


def failure_rows(host,stage,reason,template,draw_template):
    rows=[];draws=[]
    for role,_ in ROLES:
        r={c:np.nan for c in template};r.update(measurement_version='2.1.0-experimental',period_days=host['periods'][role],
            group_id=host['group_id'],epic_id=host['epic_id'],period_role=role,generation_status=stage,failure_reason=reason,reused=False,
            coverage_status='not_measured',coverage_failure_reason=reason)
        for event in ['primary','secondary']:
            r[event+'_geometry_status']=stage+':'+reason
            r[event+'_held_depth_distribution_json']='[]'
        r['secondary_status']='not_measured';rows.append(r)
        for repeat in range(CFG.crossfit_repeats):
            for fold in range(CFG.held_modulus):
                for event in ['primary','secondary']:
                    d={c:np.nan for c in draw_template};d.update(epic_id=host['epic_id'],group_id=host['group_id'],period_role=role,
                        period_days=host['periods'][role],repeat=repeat,fold=fold,event=event,reason=stage+':'+reason,
                        odd_reason=stage+':'+reason,even_reason=stage+':'+reason,fit_blocks='[]',excluded_blocks='[]',held_blocks='[]')
                    draws.append(d)
    return pd.DataFrame(rows),pd.DataFrame(draws),pd.DataFrame()


def worker_init(freeze_sha, allowed_paths):
    global ACTIVE_FREEZE, OLD_ROWS, OLD_DRAWS, OLD_SOURCES
    ACTIVE_FREEZE=freeze_sha
    OLD_ROWS=pd.read_parquet(ASSESSED/'training_measurements.parquet')
    OLD_DRAWS=pd.read_parquet(ASSESSED/'training_geometry_draws.parquet')
    OLD_SOURCES={r['epic_id']:r for r in json.loads((OLD/'training_source_manifest.json').read_text())['inputs']}
    allowed={canonical(p) for p in allowed_paths}
    def audit(event,args):
        if event=='open':
            path,mode,flags=args
            if not isinstance(path,(str,bytes)):return
            p=Path(path).resolve()
            writing=(mode and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
            if writing and not p.is_relative_to(OUT/'checkpoints'):raise PermissionError('write_outside_generation_checkpoints')
            if p.suffix.lower() in ['.fits','.fit','.fts'] and str(p) not in allowed:raise PermissionError('unauthorized_light_curve_path')
        elif event in ['os.remove','os.rename','os.rmdir']:raise PermissionError('destructive_operation_forbidden')
    sys.addaudithook(audit)


def can_reuse(host):
    if host['partition']!='train' or host['epic_id'] not in OLD_SOURCES:return False
    old=OLD_SOURCES[host['epic_id']]
    if host['group_id']!=old['group_id']:return False
    a={canonical(s['path']):s['sha256'] for s in old['inputs']}
    b={s['path']:s['sha256'] for s in host['inputs']}
    if a!=b:return False
    oldrows=OLD_ROWS[OLD_ROWS.epic_id.eq(host['epic_id'])]
    return len(oldrows)==3 and all(float(oldrows[oldrows.period_role.eq(role)].period_days.iloc[0]).hex()==float(host['periods'][role]).hex() for role,_ in ROLES)


def generate_host(host):
    start=time.monotonic();extra={};source_records=[];coverage_error=''
    assert host['contract_sha256']==ACTIVE_FREEZE
    try:
        if host['input_manifest_reason']:raise ValueError(host['input_manifest_reason'])
        for s in host['inputs']:
            if sha(s['path'])!=s['sha256']:raise ValueError('source_hash_mismatch')
        t,y,source_records=load_training_lc([s['path'] for s in host['inputs']],host['group_id'])
        reuse=can_reuse(host)
        rows=[];draws=[];coverage=[]
        for role,_ in ROLES:
            period=host['periods'][role]
            if period is None or not np.isfinite(period) or period<=0:
                temp= dict(host);temp['periods']=dict(host['periods'])
                rr,dd,_=failure_rows(temp,'scientific_input_failure','invalid_supplied_period',OLD_ROWS.columns,OLD_DRAWS.columns)
                rows.append(rr[rr.period_role.eq(role)]);draws.append(dd[dd.period_role.eq(role)]);continue
            try:
                if reuse:
                    rr=OLD_ROWS[OLD_ROWS.epic_id.eq(host['epic_id'])&OLD_ROWS.period_role.eq(role)].copy()
                    dd=OLD_DRAWS[OLD_DRAWS.epic_id.eq(host['epic_id'])&OLD_DRAWS.period_role.eq(role)].copy()
                else:
                    result,dd=measure_crossfit(t,y,period,host['group_id'],CFG)
                    rr=pd.DataFrame([result]);rr['epic_id']=host['epic_id'];rr['period_role']=role
                    dd['epic_id']=host['epic_id'];dd['group_id']=host['group_id'];dd['period_role']=role;dd['period_days']=period
                rr['generation_status']='completed';rr['failure_reason']='';rr['reused']=reuse
                # Supplemental reporting cannot modify rr or dd or affect support gates.
                rr['coverage_status']='completed';rr['coverage_failure_reason']=''
                try:
                    cc=supplemental_coverage(t,y,period,host['group_id'],dd)
                except Exception as exc:
                    rr['coverage_status']='runtime_failure';rr['coverage_failure_reason']=type(exc).__name__+':'+str(exc)
                    cc=pd.DataFrame([dict(reason='coverage_runtime_failure:'+str(exc))])
                cc['epic_id']=host['epic_id'];cc['group_id']=host['group_id'];cc['period_role']=role
                coverage.append(cc)
            except Exception as exc:
                reason=type(exc).__name__+':'+str(exc)
                rr,dd,_=failure_rows(host,'runtime_failure',reason,OLD_ROWS.columns,OLD_DRAWS.columns)
                rr=rr[rr.period_role.eq(role)];dd=dd[dd.period_role.eq(role)]
            rows.append(rr);draws.append(dd)
        measurements=pd.concat(rows,ignore_index=True);geometry=pd.concat(draws,ignore_index=True)
        cov=pd.concat(coverage,ignore_index=True) if coverage else pd.DataFrame()
    except Exception as exc:
        reason=type(exc).__name__+':'+str(exc)
        scientific={'insufficient_quality_zero_cadences','no_supported_preprocessing_block'}
        stage='scientific_input_failure' if str(exc) in scientific else ('input_failure' if isinstance(exc,(OSError,ValueError)) else 'runtime_failure')
        measurements,geometry,cov=failure_rows(host,stage,reason,OLD_ROWS.columns,OLD_DRAWS.columns)
    for frame in [measurements,geometry,cov]:
        frame['partition']=host['partition'];frame['contract_sha256']=ACTIVE_FREEZE
        frame['input_identity_sha256']=host['input_identity_sha256']
    folder=OUT/'checkpoints'/host['partition']/host['epic_id']
    folder.mkdir(parents=True,exist_ok=True)
    files={}
    for name,frame in [('measurements',measurements),('geometry_draws',geometry),('coverage',cov)]:
        path=folder/(name+'.parquet');frame.to_parquet(path,index=False);files[path.name]=sha(path)
    dump(folder/'complete.json',dict(epic_id=host['epic_id'],partition=host['partition'],contract_sha256=ACTIVE_FREEZE,
        input_identity_sha256=host['input_identity_sha256'],files_sha256=files,source_records=source_records,
        elapsed_seconds=time.monotonic()-start,reused=bool(measurements.reused.all()),statuses=measurements.generation_status.value_counts().to_dict()))
    return {'epic_id':host['epic_id'],'partition':host['partition'],'reused':bool(measurements.reused.all()),'statuses':measurements.generation_status.value_counts().to_dict(),'seconds':time.monotonic()-start}


def valid_checkpoint(host):
    folder=OUT/'checkpoints'/host['partition']/host['epic_id'];path=folder/'complete.json'
    if not path.exists():return False
    record=json.loads(path.read_text())
    assert record['contract_sha256']==host['contract_sha256'] and record['input_identity_sha256']==host['input_identity_sha256']
    for name,h in record['files_sha256'].items():assert sha(folder/name)==h,'checkpoint_changed'
    return True


def run(workers=10):
    record=verify_freeze()
    verify_assessment() # also proves prior training artifacts' exact reuse provenance
    for name,h in json.loads((OUT/'input_commitment.json').read_text()).items():assert sha(OUT/name)==h
    hosts=json.loads((OUT/'input_manifest.json').read_text())['hosts']
    pending=[h for h in hosts if not valid_checkpoint(h)]
    paths=[s['path'] for h in hosts for s in h['inputs']]
    (OUT/'checkpoints').mkdir(exist_ok=True)
    print('GENERATE',len(pending),'pending;',len(hosts)-len(pending),'verified checkpoints;',workers,'workers',flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=worker_init,initargs=(record['contract_sha256'],paths)) as pool:
        futures={pool.submit(generate_host,h):h for h in pending}
        finished=0
        for future in as_completed(futures):
            result=future.result();finished+=1
            if finished%20==0 or any(s!='completed' for s in result['statuses']):
                print(json.dumps(dict(done=finished,total=len(pending),**result)),flush=True)
    print('GENERATION COMPLETE',flush=True)


def report():
    record=verify_freeze();hosts=json.loads((OUT/'input_manifest.json').read_text())['hosts']
    assert all(valid_checkpoint(h) for h in hosts), 'incomplete_generation'
    availability=[];reasons=[];missing=[];host_rows=[];output_files=[]
    for partition,expected in EXPECTED.items():
        selected=[h for h in hosts if h['partition']==partition]
        parts={name:[] for name in ['measurements','geometry_draws','coverage']}
        for host in selected:
            folder=OUT/'checkpoints'/partition/host['epic_id']
            for name in parts:parts[name].append(pd.read_parquet(folder/(name+'.parquet')))
        combined={name:pd.concat(frames,ignore_index=True) for name,frames in parts.items()}
        m=combined['measurements'];g=combined['geometry_draws']
        assert len(m)==expected*3 and m.epic_id.nunique()==expected and not m.duplicated(['epic_id','period_role']).any()
        assert len(g)==expected*3*24
        assert set(m.epic_id)=={h['epic_id'] for h in selected}
        for name,frame in combined.items():
            for ext in ['parquet','csv']:
                path=OUT/(partition+'_'+name+'.'+ext)
                if ext=='parquet':frame.to_parquet(path,index=False)
                else:frame.to_csv(path,index=False,float_format='%.17g')
                output_files.append(path)
        for role,_ in ROLES:
            r=m[m.period_role.eq(role)];ok=r.generation_status.eq('completed')
            availability.append(dict(partition=partition,period_role=role,expected_hosts=expected,completed_host_rows=len(r),
                expected_harmonic_rows=expected,algorithm_completed_rows=int(ok.sum()),
                primary_reports=int(r.primary_depth.notna().sum()),secondary_depth_reports=int(r.secondary_depth.notna().sum()),
                separate_secondary_reports=int(r.secondary_status.eq('separate_event_supported_photometrically').sum()),
                runtime_failure_rows=int(r.generation_status.eq('runtime_failure').sum()),input_failure_rows=int(r.generation_status.eq('input_failure').sum()),
                scientific_input_failure_rows=int(r.generation_status.eq('scientific_input_failure').sum()),reused_rows=int(r.reused.sum())))
            for field in ['generation_status','failure_reason','primary_geometry_status','secondary_geometry_status','secondary_status']:
                for reason,n in r[field].fillna('missing').value_counts(dropna=False).items():
                    reasons.append(dict(partition=partition,period_role=role,field=field,reason=reason,count=int(n)))
            for col in r.columns:missing.append(dict(partition=partition,period_role=role,field=col,n_missing=int(r[col].isna().sum()),n_rows=len(r)))
        for eid,r in m.groupby('epic_id'):
            host_rows.append(dict(epic_id=eid,partition=partition,n_harmonic_rows=len(r),n_algorithm_completed=int(r.generation_status.eq('completed').sum()),
                n_primary_reports=int(r.primary_depth.notna().sum()),n_secondary_depth_reports=int(r.secondary_depth.notna().sum()),
                statuses_json=json.dumps(r.generation_status.value_counts().to_dict(),sort_keys=True)))
    a=pd.DataFrame(availability);a.to_csv(OUT/'availability.csv',index=False)
    pd.DataFrame(reasons).to_csv(OUT/'abstention_and_failure_reasons.csv',index=False)
    pd.DataFrame(missing).to_csv(OUT/'missingness.csv',index=False)
    pd.DataFrame(host_rows).to_csv(OUT/'host_completion.csv',index=False)
    lines=['# Harmonic measurement 2.1.0 — train/validation availability','',
        'The exact assessed measurement algorithm is frozen. No classifier was trained; no labels, prediction errors or model metrics were joined. Scientific P was supplied from prior full-host estimation. Depth intervals remain descriptive, not unconditional significance.','',
        '| Partition | Harmonic | Rows / expected | Algorithm completed | Primary depth | Secondary depth | Separate secondary | Runtime failures | Input failures | Scientific input failures | Reused |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in a.itertuples():lines.append(f'| {r.partition} | {r.period_role} | {r.completed_host_rows}/{r.expected_hosts} | {r.algorithm_completed_rows} | {r.primary_reports} | {r.secondary_depth_reports} | {r.separate_secondary_reports} | {r.runtime_failure_rows} | {r.input_failure_rows} | {r.scientific_input_failure_rows} | {r.reused_rows} |')
    lines+=['','Primary/secondary depth report means a finite aggregate depth under the unchanged geometry/support gates. Separate-secondary support additionally requires the frozen photometric interpretation. Signed/nonpositive reported depths are not significance. A completed algorithm row may still abstain. Runtime/input failures retain rows with NaNs; status booleans are unknown for unmeasured rows.','',
            'Host completion: train 1,071/1,071 and validation 364/364; harmonic rows 3,213/3,213 and 1,092/1,092.','',
            'Coverage tables reproduce epoch coverage from saved geometry without affecting selection or measurements. They include failed/gap epochs in mean coverage, matching the frozen epoch helper; missing geometry is NaN with a reason.','',
            'Detailed counts: `availability.csv`, `host_completion.csv`, `missingness.csv`, and `abstention_and_failure_reasons.csv`. Geometry draws retain the original statuses and signed held distributions.','',
            f'Contract identity SHA256: `{record["contract_sha256"]}`. Protocol SHA256: `{PROTOCOL_SHA}`. Exact file hashes are in `artifact_hashes.json`; frozen code/configuration/evidence are in `freeze/`.','']
    (OUT/'AVAILABILITY_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    output_files += [OUT/p for p in ['availability.csv','host_completion.csv','missingness.csv','abstention_and_failure_reasons.csv','AVAILABILITY_REPORT.md','input_manifest.json','input_commitment.json','supplied_periods_train_validation.csv']]
    output_files += list(FREEZE.rglob('*'))
    for name in ['focused_tests.txt','focused_test_result.json','generation_tests.txt','generation_test_result.json','final_verification.json']:
        if (OUT/name).exists():output_files.append(OUT/name)
    dump(OUT/'artifact_hashes.json',{str(p.relative_to(OUT)):sha(p) for p in output_files if p.is_file()})
    print(a.to_string(index=False),flush=True)


if __name__=='__main__':
    command=sys.argv[1]
    if command=='freeze':prepare()
    elif command=='inputs':input_manifest()
    elif command=='run':run(int(sys.argv[2]) if len(sys.argv)>2 else 10)
    elif command=='report':report()
    elif command=='verify':print(verify_freeze()['contract_sha256'])
    else:raise ValueError(command)
