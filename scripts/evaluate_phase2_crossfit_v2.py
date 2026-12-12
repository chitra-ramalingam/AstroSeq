"""Bounded replay using ONLY the existing v2 training snapshot and source manifest."""
from pathlib import Path
import sys
import json
import hashlib
import os
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.Classifiers.K2.ExperimentalV2.harmonic_measurements import Config,circular_delta
from src.Classifiers.K2.ExperimentalV2.crossfit import measure_crossfit
from scripts.prototype_phase2_harmonics_v2 import load_training_lc

OUT=ROOT/'experiments/phase2/harmonic_measurements_v2_0_0_training'
DEST=OUT/'crossfit'
CFG=Config()

def restrict_writes():
    """Guard data work against writes to v1/frozen artifacts, without reading them."""
    def audit(event,args):
        if event=='open':
            path,mode,flags=args
            if isinstance(path,(str,bytes)) and ((mode and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
                resolved=Path(path).resolve()
                if not resolved.is_relative_to(DEST.resolve()):
                    raise PermissionError('crossfit_write_outside_experimental_destination: '+str(resolved))
        elif event in ['os.remove','os.rename','os.rmdir']:
            raise PermissionError('crossfit_destructive_operation_forbidden')
    sys.addaudithook(audit)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')

def prepare():
    DEST.mkdir(exist_ok=True)
    if (DEST/'protocol.json').exists():raise RuntimeError('protocol_already_committed')
    cases=[dict(name='narrow',period=2.31,phase=.23,width=.061302,depth=.01,secondary_depth=0.,span=160.,missing=''),
           dict(name='boundary',period=2.31,phase=.999,width=.081736,depth=.01,secondary_depth=0.,span=160.,missing=''),
           dict(name='sparse_long',period=31.7,phase=.23,width=.163472,depth=.01,secondary_depth=0.,span=80.,missing=''),
           dict(name='missing_odd',period=2.31,phase=.23,width=.081736,depth=.01,secondary_depth=0.,span=160.,missing='odd'),
           dict(name='missing_even',period=2.31,phase=.23,width=.081736,depth=.01,secondary_depth=0.,span=160.,missing='even'),
           dict(name='double_period',period=2.31,phase=.23,width=.081736,depth=.01,secondary_depth=0.,span=160.,missing='',measure_multiplier=2),
           dict(name='equal_half',period=2.31,phase=.23,width=.081736,depth=.01,secondary_depth=.01,span=160.,missing=''),
           dict(name='null',period=2.31,phase=.23,width=.081736,depth=0.,secondary_depth=0.,span=160.,missing=''),
           dict(name='unequal_secondary',period=2.31,phase=.23,width=.081736,depth=.01,secondary_depth=.004,span=160.,missing='')]
    protocol=dict(version='2.1.0-experimental',seeds=list(range(7301,7313)),injection_grid=cases,cadence_days=.020434,noise_sd=.0002,
                  null_controls=['null','narrow','boundary','missing_odd','missing_even','double_period','equal_half'],
                  metrics=['center_error_days','width_error_days','reported_interval_coverage','draw_interval_coverage','abstention','identity_switch_frequency','false_separate_secondary_support'],
                  acceptance=dict(center_error_max_width_fraction=.5,width_error_max_fraction=.5,recovery_success_min_fraction=.9,
                                  reported_interval_coverage_min=.9,minimum_coverage_denominator=8,
                                  regular_primary_availability_min=.5,unequal_secondary_support_min=.5,
                                  sparse_abstention_fraction=1.,false_separate_secondary_support_max=.05,
                                  equal_or_double_identity_abstention_fraction=1.,determinism_and_leakage_tests='all pass'),
                  interval_interpretation='Descriptive cross-fit envelope of conditional block-bootstrap intervals, NOT an unconditional confidence interval or significance; coverage is an empirical diagnostic for the injected depth.',
                  coverage_population='primary narrow, boundary, missing_odd, missing_even, unequal_secondary; secondary unequal_secondary; stable reports only, availability and denominator reported separately',
                  recovery_population='same primary cases, each with one physical primary; median detected refit error including unstable rows',
                  identity='post-fit first jointly detected draw anchor; minimum summed circular distance; exact tie keeps identity; never feeds fitting',
                  period_provenance='Training scientific P previously estimated from full host; preserve supplied P/2,P,2P. Synthetic truth periods fixed in grid.',
                  no_tuning='Do not change configuration or acceptance criteria after evaluation; failed criteria imply no freeze.')
    config=asdict(CFG);config.update(version='2.1.0-experimental',status='proposed_not_frozen')
    dump(DEST/'configuration.json',config);dump(DEST/'protocol.json',protocol)
    dump(DEST/'protocol_commitment.json',{p:sha(DEST/p) for p in ['protocol.json','configuration.json']})
    print('Precommitted',sha(DEST/'protocol.json'),flush=True)

def verify():
    for p,h in json.loads((DEST/'protocol_commitment.json').read_text()).items():
        assert sha(DEST/p)==h,'precommitment changed'
    config=json.loads((DEST/'configuration.json').read_text());actual=asdict(CFG)
    for k,v in actual.items():
        if k!='version':assert config[k]==(list(v) if isinstance(v,tuple) else v),k

def synthetic(job):
    restrict_writes()
    case,seed,protocol=job
    t=np.arange(0,case['span'],protocol['cadence_days'])
    y=np.random.default_rng(seed).normal(0,protocol['noise_sd'],len(t))
    p=case['period'];phase=case['phase'];width=case['width']
    y[np.abs(circular_delta(t/p,phase))*p<width/2]-=case['depth']
    y[np.abs(circular_delta(t/p,(phase+.5)%1))*p<width/2]-=case['secondary_depth']
    if case['missing']:
        epoch=np.floor(t/p-phase+.5).astype(int)
        keep=epoch%2==(0 if case['missing']=='odd' else 1);t,y=t[keep],y[keep]
    measured=p*case.get('measure_multiplier',1)
    r,d=measure_crossfit(t,y,measured,f'synthetic-{seed}',CFG)
    r.update(case=case['name'],seed=seed)
    for event in ['primary','secondary']:
        dd=d[d.event.eq(event)&d.detected]
        truth_phase=phase if event=='primary' else (phase+.5)%1
        if case['name']=='double_period':centers=[phase/2,phase/2+.5]
        elif case['name']=='equal_half':centers=[phase,(phase+.5)%1]
        else:centers=[truth_phase]
        errors=[min(abs(circular_delta(c,ref))*measured for ref in centers) for c in dd.center_phase]
        truth=case['depth'] if event=='primary' else case['secondary_depth']
        if case['name']=='double_period':truth=case['depth']
        r[event+'_center_error_days']=float(np.median(errors)) if errors and truth>0 else np.nan
        r[event+'_width_error_days']=float(np.median(abs(dd.width_days-width))) if len(dd) and truth>0 else np.nan
        r[event+'_truth_depth']=truth;r[event+'_truth_width_days']=width
        r[event+'_interval_covered']=float(r[event+'_interval_low']<=truth<=r[event+'_interval_high']) if np.isfinite(r[event+'_interval_low']) and truth>0 else np.nan
        good=d[d.event.eq(event)&d.usable]
        r[event+'_draw_interval_coverage']=float(((good.held_ci_low<=truth)&(truth<=good.held_ci_high)).mean()) if len(good) and truth>0 else np.nan
    d['case']=case['name'];d['seed']=seed
    return r,d

def training(job):
    restrict_writes()
    record,host=job
    for source in record['inputs']:assert sha(source['path'])==source['sha256'],'training source changed'
    t,y,_=load_training_lc([s['path'] for s in record['inputs']],record['group_id'])
    rows=[];draws=[]
    for role,mult in [('p_half',.5),('p',1.),('2p',2.)]:
        p=float(host['validation_period_days'])*mult # legacy column NAME in training-only snapshot
        assert np.isclose(p,float(host[role+'_period_days']),rtol=1e-12)
        r,d=measure_crossfit(t,y,p,record['group_id'],CFG)
        r.update(epic_id=record['epic_id'],period_role=role)
        d['epic_id']=record['epic_id'];d['group_id']=record['group_id'];d['period_role']=role;d['period_days']=p
        rows.append(r);draws.append(d)
    return rows,pd.concat(draws,ignore_index=True)

def run(kind):
    verify()
    protocol=json.loads((DEST/'protocol.json').read_text())
    if kind=='synthetic':
        jobs=[(case,seed,protocol) for case in protocol['injection_grid'] for seed in protocol['seeds']];fn=synthetic
    else:
        manifest=json.loads((OUT/'training_source_manifest.json').read_text())['inputs']
        hosts=pd.read_csv(OUT/'training_input_diagnostics.csv').set_index('epic_id')
        assert set(hosts.index)=={r['epic_id'] for r in manifest}
        jobs=[(r,hosts.loc[r['epic_id']].to_dict()) for r in manifest];fn=training
    rows=[];draws=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(r,d) in enumerate(pool.map(fn,jobs)):
            rows.extend(r if isinstance(r,list) else [r]);draws.append(d)
            if i%5==0:print(kind,i+1,'/',len(jobs),flush=True)
    table=pd.DataFrame(rows);geometry=pd.concat(draws,ignore_index=True)
    table.to_csv(DEST/(kind+'_measurements.csv'),index=False,float_format='%.17g')
    geometry.to_csv(DEST/(kind+'_geometry_draws.csv'),index=False,float_format='%.17g')
    table.to_parquet(DEST/(kind+'_measurements.parquet'),index=False)
    geometry.to_parquet(DEST/(kind+'_geometry_draws.parquet'),index=False)
    dump(DEST/(kind+'_hashes.json'),{p.name:sha(p) for p in [DEST/(kind+'_measurements.csv'),DEST/(kind+'_geometry_draws.csv')]})
    print(kind,'complete',flush=True)

def reproduce():
    for kind in ['synthetic','training']:run(kind)
    files=[DEST/(kind+'_'+table+'.'+ext) for kind in ['synthetic','training'] for table in ['measurements','geometry_draws'] for ext in ['csv','parquet']]
    before={p.name:sha(p) for p in files}
    for kind in ['synthetic','training']:run(kind)
    after={p.name:sha(p) for p in files}
    dump(DEST/'reproduction_check.json',dict(identical=before==after,first=before,second=after,
         write_scope='Worker audit hooks permit writes only beneath experimental crossfit/; v1 and frozen paths cannot be written. No evaluation population was opened.'))
    assert before==after,'nondeterministic artifacts'

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode in ['synthetic','training']:run(mode)
    elif mode=='reproduce':reproduce()
    else:raise ValueError(mode)
