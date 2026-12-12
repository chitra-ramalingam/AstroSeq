"""One precommitted supplementary-feature CatBoost experiment; development only."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import csv
import json
import hashlib
import importlib.metadata
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import train_phase2_baseline as v1

BASE=ROOT/'experiments/phase2/baseline_v1'
V2=ROOT/'experiments/phase2/harmonic_measurements_v2_1_0_frozen_train_validation'
OUT=ROOT/'experiments/phase2/supplementary_harmonics_v2_1_0_v1_20260916'
SPLIT=ROOT/'docs/phase2/split_freeze_v1'
ROLES=['p_half','p','2p']
EXPECTED={'train':1071,'validation':364}
CLASSES=v1.CLASSES

# Fixed from contract categories, without outcome-dependent selection.
SPEC=[
 ('primary_depth',['primary_depth'],'identity','Median usable held medians, reported only when primary geometry/support/switch gates pass.'),
 ('secondary_depth',['secondary_depth'],'identity','Median usable held medians, reported only when secondary geometry/support/switch gates pass; not a physical secondary classification.'),
 ('primary_envelope_width',['primary_interval_high','primary_interval_low'],'difference','Upper minus lower descriptive primary envelope: 97.5th percentile of draw conditional upper limits minus 2.5th percentile of draw conditional lower limits; relative-flux units, not significance.'),
 ('secondary_envelope_width',['secondary_interval_high','secondary_interval_low'],'difference','Same descriptive envelope width for the proposed secondary; no geometry is remeasured.'),
 ('primary_geometry_unstable',['primary_geometry_unstable'],'boolean','Fewer than two detections, detection fraction <.8, circular centre dispersion in days >half median width, width SD >half median width, or grid-edge fraction >.5. Unknown stays NaN.'),
 ('primary_event_detection_frequency',['primary_event_detection_frequency'],'identity','Detected primary refits divided by all 12 draws, including non-detections.'),
 ('secondary_event_detection_frequency',['secondary_event_detection_frequency'],'identity','Detected proposed-secondary refits divided by all 12 draws, including non-detections.'),
 ('primary_n_independent_blocks',['primary_n_independent_blocks'],'identity','Distinct absolute blocks in the union of usable primary excluded-block measurements; not draw count.'),
 ('secondary_n_independent_blocks',['secondary_n_independent_blocks'],'identity','Distinct absolute blocks in the union of usable secondary excluded-block measurements; not draw count.'),
 ('secondary_unresolved_event_identity',['secondary_unresolved_event_identity'],'boolean','Switch fraction >.1, additionally set for existing half-cycle equal-depth/repeated-primary interpretation; unknown stays NaN.'),
 ('primary_depth_available',['primary_depth','generation_status'],'availability','Numeric view of contract depth availability: 1 for finite primary aggregate depth, 0 for missing depth after completed measurement, NaN if measurement did not complete. generation_status is used only to distinguish unknown; it is not a predictor.'),
 ('secondary_depth_available',['secondary_depth','generation_status'],'availability','Same tri-state availability view for secondary aggregate depth. Availability is bookkeeping, not an invented scientific measurement.'),
]


def sha(path):return v1.sha(path)
def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def now():return datetime.now(timezone.utc).isoformat()


def checked_inputs():
    checked={}
    def check(path,expected):
        assert sha(path)==expected,'input_hash_mismatch: '+str(path)
        checked[str(path.relative_to(ROOT))]=expected
    baseline=json.loads((BASE/'artifact_hashes.json').read_text())
    names=['configuration.json','dependency_versions.json','development_assignments.csv','feature_lists.json','input_hashes.json',
           'training_script.py','full_catboost/features.json','full_catboost/resolved_parameters.json',
           'full_catboost/metrics.json','full_catboost/validation_predictions.csv']
    for name in names:check(BASE/name,baseline[name])
    check(ROOT/'scripts/train_phase2_baseline.py',baseline['training_script.py'])
    old_inputs=json.loads((BASE/'input_hashes.json').read_text())
    # Opaque checksum of the existing table; only filtered development columns are decoded below.
    for name in ['docs/phase2/split_freeze_v1/freeze.json','docs/phase2/split_freeze_v1/split_manifest.csv',
                 'docs/phase2/split_freeze_v1/feature_policy.json',v1.TABLE]:check(ROOT/name,old_inputs[name])
    hashes=json.loads((V2/'artifact_hashes.json').read_text());hashes={k.replace('\\','/'):h for k,h in hashes.items()}
    names=['train_measurements.parquet','validation_measurements.parquet','freeze/measurement_freeze.json',
           'freeze/freeze_checksum.json','freeze/MEASUREMENT_CONTRACT.md','freeze/configuration.json',
           'freeze/protocol.json','freeze/protocol_commitment.json']
    for name in names:check(V2/name,hashes[name])
    freeze=json.loads((V2/'freeze/measurement_freeze.json').read_text())
    assert freeze['status']=='frozen_experimental_measurement'
    assert freeze['contract_sha256']=='eb4c92ba335a3a7e7fce002ab45391b1fdbff730edd15fb2f732c3f17f1faf16'
    assert sha(V2/'freeze/measurement_freeze.json')==json.loads((V2/'freeze/freeze_checksum.json').read_text())['measurement_freeze.json']
    assert sha(V2/'freeze/protocol.json')=='8514f8c81b40167de0fd14af452fd118fc47ba4b0d304b84b7d91ed8d54f8518'
    for name,key in [('configuration.json','configuration_sha256'),('MEASUREMENT_CONTRACT.md','contract_sha256'),('protocol.json','protocol_sha256')]:
        assert sha(V2/'freeze'/name)==freeze['contract_identity'][key]
    deps=json.loads((BASE/'dependency_versions.json').read_text())
    for name,version in deps['packages'].items():assert importlib.metadata.version(name)==version,'dependency_changed: '+name
    config=json.loads((BASE/'configuration.json').read_text())
    assert config['parameters']==v1.PARAMS and config['early_stopping_rounds']==75 and config['use_best_model']
    return checked,config,freeze


def membership():
    rows=[]
    with (SPLIT/'split_manifest.csv').open(newline='',encoding='utf-8-sig') as f:
        reader=csv.reader(f);header=next(reader);part=header.index('partition')
        indices={k:header.index(k) for k in ['epic_id','group_id','model_physical_target','partition']}
        for values in reader:
            if values[part] in EXPECTED:rows.append({k:values[i] for k,i in indices.items()})
    frame=pd.DataFrame(rows)
    assert frame.groupby('partition').size().to_dict()==EXPECTED and frame.epic_id.is_unique
    saved=pd.read_csv(BASE/'development_assignments.csv')
    pd.testing.assert_frame_equal(frame.sort_values(['partition','epic_id']).reset_index(drop=True)[saved.columns],
                                  saved.sort_values(['partition','epic_id']).reset_index(drop=True))
    return frame


def supplement(table,ids):
    if table.duplicated(['epic_id','period_role']).any():raise ValueError('duplicate_harmonic_row')
    assert set(table.epic_id)==set(ids) and len(table)==3*len(ids)
    result=pd.DataFrame(index=pd.Index(ids,name='epic_id'))
    for role in ROLES:
        r=table[table.period_role.eq(role)].set_index('epic_id').loc[ids]
        assert len(r)==len(ids)
        for name,sources,operation,_ in SPEC:
            if operation=='difference':values=r[sources[0]].astype(float)-r[sources[1]].astype(float)
            elif operation=='availability':
                values=r[sources[0]].notna().astype(float).where(r.generation_status.eq('completed'),np.nan)
            elif operation=='boolean':
                assert r[sources[0]].dropna().isin([True,False,0,1]).all()
                values=r[sources[0]].astype(float)
            else:values=r[sources[0]].astype(float)
            result['v2_'+role+'_'+name]=values
    return result.replace([np.inf,-np.inf],np.nan)


def directed(y,pred,weights=None):
    w=np.ones(len(y)) if weights is None else np.asarray(weights)
    nc=w[y==0].sum();ne=w[y==1].sum();nn=w[y==2].sum()
    ce=w[(y==0)&(pred==1)].sum();ec=w[(y==1)&(pred==0)].sum()
    return dict(candidate_to_eb_count=float(ce),candidate_to_eb_rate=float(ce/nc) if nc else np.nan,
                eb_to_candidate_count=float(ec),eb_to_candidate_rate=float(ec/ne) if ne else np.nan,
                mean_directed_error=float((ce/nc+ec/ne)/2) if nc and ne else np.nan,
                candidate_eb_to_noise_count=float(w[(y<2)&(pred==2)].sum()),
                true_noise_count=float(w[(y==2)&(pred==2)].sum()),noise_recall=float(w[(y==2)&(pred==2)].sum()/nn) if nn else np.nan)


def bootstrap(y,old,new,groups,seed=20260916,replicates=10000):
    unique,indices=np.unique(np.asarray(groups),return_inverse=True)
    rng=np.random.default_rng(seed);values=[]
    for _ in range(replicates):
        multiplicity=np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique))
        weights=multiplicity[indices]
        a=directed(y,old,weights)['mean_directed_error'];b=directed(y,new,weights)['mean_directed_error']
        if np.isfinite(a-b):values.append(a-b)
    assert len(values)>=.99*replicates,'insufficient_bootstrap_replicates'
    lo,hi=np.quantile(values,[.025,.975])
    return dict(seed=seed,replicates=replicates,usable_replicates=len(values),n_groups=len(unique),
                reduction_ci_low=float(lo),reduction_ci_high=float(hi),spans_zero=bool(lo<=0<=hi)),values


def gate(new,baseline,macro,baseline_macro,interval):
    checks=dict(reduction_at_least_3pp=baseline['mean_directed_error']-new['mean_directed_error']>=.03,
        candidate_to_eb_not_worse=new['candidate_to_eb_rate']<=baseline['candidate_to_eb_rate'],
        eb_to_candidate_not_worse=new['eb_to_candidate_rate']<=baseline['eb_to_candidate_rate'],
        candidate_eb_to_noise_at_most_8=new['candidate_eb_to_noise_count']<=8,
        noise_recall_at_least_half=new['noise_recall']>=20/40,macro_f1_not_lower=macro>=baseline_macro)
    passed=all(checks.values())
    conclusion=('does not improve sufficiently' if not passed else
                'passes the development gate' if interval['reduction_ci_low']>0 else 'inconclusive')
    return dict(checks=checks,numerical_gate_passed=passed,conclusion=conclusion)


def prepare():
    if OUT.exists():raise FileExistsError('experiment_already_exists')
    OUT.mkdir(parents=True)
    (OUT/'AMENDMENT.md').write_text('# Protocol amendment before training\n\nThe earlier replacement proposal is explicitly revised to a supplementary-feature comparison: unchanged full_catboost v1 versus v1 plus compact frozen measurement 2.1.0 aggregates. The reason is the previously documented label-blind sparse v2 depth availability. No baseline feature is removed. Feature choices use contract categories only, not labels, validation errors or performance. V1 and all frozen artifacts remain unchanged. Exactly one augmented configuration is permitted. These are exploratory validation results from post-test-informed development, not an independent performance claim.\n',encoding='utf-8')
    checked,config,freeze=checked_inputs()
    features=json.loads((BASE/'full_catboost/features.json').read_text())
    assert features==v1.feature_sets(json.loads((SPLIT/'feature_policy.json').read_text()))['full_catboost']
    assert len(SPEC)==12 and len(features)==325
    mappings=[]
    for role in ROLES:
        for name,sources,operation,definition in SPEC:
            mappings.append(dict(name='v2_'+role+'_'+name,period_role=role,sources=sources,operation=operation,definition=definition,
                contract='freeze/MEASUREMENT_CONTRACT.md: Geometry stability and identity; Cross-fit output fields',
                contract_sha256=freeze['contract_identity']['contract_sha256'],
                source_table='frozen aggregate measurements only; never geometry draws'))
    ordered=features+[m['name'] for m in mappings]
    dump(OUT/'supplementary_allowlist.json',mappings);dump(OUT/'ordered_features.json',ordered)
    # All selection decisions are now written, before loading development targets or comparing predictions.
    manifest=membership();development=v1.load_development(manifest,features,ROOT/v1.TABLE)
    availability=[]
    for partition,rows in development.items():
        assert len(rows)==EXPECTED[partition]
        table=pd.read_parquet(V2/(partition+'_measurements.parquet'))
        assert table.partition.eq(partition).all() and table.contract_sha256.eq(freeze['contract_sha256']).all()
        for eid,g in table.groupby('epic_id'):
            assert g.group_id.nunique()==1
        assert table[['epic_id','group_id']].drop_duplicates().set_index('epic_id').group_id.to_dict()==rows.set_index('epic_id').group_id.to_dict()
        addon=supplement(table,rows.epic_id.tolist())
        x=rows.set_index('epic_id')[features].astype(float).replace([np.inf,-np.inf],np.nan).join(addon)
        assert list(x.columns)==ordered and len(x)==EXPECTED[partition]
        assert rows.model_physical_target.value_counts().to_dict()==config['supports'][partition]
        x.to_parquet(OUT/(partition+'_features.parquet'))
        rows[['epic_id','group_id','model_physical_target']].to_csv(OUT/(partition+'_assignments.csv'),index=False)
        dump(OUT/(partition+'_missingness.json'),x.isna().sum().astype(int).to_dict())
        host=table.assign(primary_available=table.primary_depth.notna(),secondary_available=table.secondary_depth.notna(),
                          both_same_harmonic=table.primary_depth.notna()&table.secondary_depth.notna(),
                          separate=table.secondary_status.eq('separate_event_supported_photometrically')).groupby('epic_id')
        availability.append(dict(partition=partition,hosts=len(rows),primary_any_harmonic=int(host.primary_available.any().sum()),
             secondary_any_harmonic=int(host.secondary_available.any().sum()),both_same_harmonic=int(host.both_same_harmonic.any().sum()),
             separate_any_harmonic=int(host.separate.any().sum()),
             scientific_input_failure_hosts=int(table.loc[table.generation_status.eq('scientific_input_failure'),'epic_id'].nunique())))
    val=development['validation'];saved=pd.read_csv(BASE/'full_catboost/validation_predictions.csv',float_precision='round_trip')
    assert saved.epic_id.is_unique and set(saved.epic_id)==set(val.epic_id)
    saved=saved.set_index('epic_id').loc[val.epic_id].reset_index()
    pd.testing.assert_frame_equal(saved[['epic_id','group_id','model_physical_target']],val[['epic_id','group_id','model_physical_target']].reset_index(drop=True))
    probabilities=saved[['probability__'+c for c in CLASSES]].to_numpy()
    y=val.model_physical_target.map(config['class_mapping']).to_numpy()
    assert np.array_equal(np.asarray(CLASSES)[probabilities.argmax(1)],saved.predicted_class)
    oldmetrics=v1.metrics(y,probabilities,CLASSES);exact=json.loads((BASE/'full_catboost/metrics.json').read_text())
    assert oldmetrics['macro_f1']==exact['macro_f1']
    assert oldmetrics['confusion_matrix']==[[232,19,7],[15,50,1],[12,8,20]]==exact['confusion_matrix']
    for c in CLASSES:
        for metric in ['precision','recall','f1','average_precision']:
            assert abs(oldmetrics['per_class'][c][metric]-exact['per_class'][c][metric])<1e-14
    saved.to_parquet(OUT/'baseline_validation_predictions.parquet',index=False)
    dump(OUT/'baseline_reproduction_check.json',dict(matched=True,macro_f1_exact=exact['macro_f1'],metrics=oldmetrics,retrained=False))
    counts=config['supports']['train'];expected_weights=[max(counts.values())/counts[c] for c in CLASSES]
    configuration=dict(parameters=config['parameters'],early_stopping_rounds=75,use_best_model=True,
        class_mapping=config['class_mapping'],class_weights_training_formula='max class count / class count; CatBoost Balanced',
        expected_class_weights=expected_weights,preprocessing=config['preprocessing'],classification='default argmax, class order 0,1,2',
        baseline_features=len(features),supplementary_features=len(mappings),total_features=len(ordered),configuration_count=1)
    protocol=dict(version='supplementary-v1-plus-frozen-harmonics-2.1.0',created_utc=now(),amendment='AMENDMENT.md',
        feature_selection='Fixed contract-category choices: retain all v1 features; aggregate views only, no labels/errors/performance selection; no raw draws. Primary geometry stability and secondary identity ambiguity represent the two roles; both detection/support/availability quantities are retained.',
        missingness='Original NaNs preserved; boolean unknown remains NaN, never false. Availability is 0 only for completed measurements with unavailable depth; input failures remain unknown. Envelopes are descriptive, not significance.',
        expected_hosts=EXPECTED,configuration_count=1,maximum_iterations=600,early_stopping='Patience 75 on unweighted validation multiclass log loss; retain best iteration.',
        baseline='Saved full_catboost validation predictions; never retrain unless a concrete reproducibility mismatch is resolved before this run.',
        development_gate=dict(baseline_mean_directed_error=(19/258+15/66)/2,minimum_absolute_reduction=.03,
            candidate_to_eb_max=19/258,eb_to_candidate_max=15/66,candidate_eb_to_noise_max=8,noise_recall_min=20/40,macro_f1_min=exact['macro_f1']),
        bootstrap=dict(seed=20260916,replicates=10000,method='Uniform resampling of all validation group_id clusters with replacement; same whole-group multiplicities for both models; recompute class denominators per draw; no refit.',
             interval='percentile 95%, 2.5/97.5 percentiles of paired baseline-minus-augmented mean directed error',minimum_valid_fraction=.99),
        conclusion_rule='If any numerical gate fails: does not improve sufficiently. If every numerical gate passes but the paired interval includes zero or is not strictly positive: inconclusive. Otherwise: passes the development gate.',
        reporting=['macro-F1','balanced accuracy','per-class precision/recall/F1/AP','confusion matrices','directed errors','noise errors/recall','paired fixes/regressions','distinct-host v2 availability'],
        no_sweep=True,no_calibration=True,no_threshold_tuning=True,no_iterative_feature_selection=True,no_test_access=True,
        interpretation='Exploratory validation results from post-test-informed development, not an independent performance claim.',code_sha256=sha(__file__),
        measurement_contract_sha256=freeze['contract_sha256'])
    dump(OUT/'configuration.json',configuration);dump(OUT/'protocol.json',protocol)
    dump(OUT/'distinct_host_availability.json',availability);dump(OUT/'input_hashes.json',checked)
    dump(OUT/'precommitment.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print('PRECOMMITTED',sha(OUT/'protocol.json'),'features',len(ordered),flush=True)


def verify_commitment():
    for name,h in json.loads((OUT/'precommitment.json').read_text()).items():assert sha(OUT/name)==h,name
    protocol=json.loads((OUT/'protocol.json').read_text());assert sha(__file__)==protocol['code_sha256']
    for name,h in json.loads((OUT/'input_hashes.json').read_text()).items():assert sha(ROOT/name)==h,name
    return protocol


def train():
    protocol=verify_commitment()
    # Exclusive marker prevents accidental second fits even after an interrupted run.
    with (OUT/'training_started.json').open('x',encoding='utf-8') as f:json.dump(dict(started_utc=now(),protocol_sha256=sha(OUT/'protocol.json')),f)
    config=json.loads((OUT/'configuration.json').read_text());features=json.loads((OUT/'ordered_features.json').read_text())
    x={p:pd.read_parquet(OUT/(p+'_features.parquet')) for p in EXPECTED}
    rows={p:pd.read_csv(OUT/(p+'_assignments.csv')) for p in EXPECTED}
    y={p:rows[p].model_physical_target.map(config['class_mapping']).to_numpy() for p in EXPECTED}
    for p in EXPECTED:assert list(x[p].columns)==features and list(x[p].index)==rows[p].epic_id.tolist()
    model=CatBoostClassifier(**config['parameters'])
    model.fit(x['train'],y['train'],eval_set=(x['validation'],y['validation']),early_stopping_rounds=75,use_best_model=True)
    model.save_model(str(OUT/'model.cbm'))
    assert np.array_equal(model.classes_,np.arange(3))
    resolved=model.get_all_params();oldparams=json.loads((BASE/'full_catboost/resolved_parameters.json').read_text())
    assert resolved['class_weights']==oldparams['class_weights']
    for key in ['depth','learning_rate','l2_leaf_reg','bootstrap_type','bagging_temperature','random_seed','iterations','od_wait','nan_mode','random_strength','border_count']:
        assert resolved[key]==oldparams[key],key
    probabilities=model.predict_proba(x['validation'])
    reloaded=CatBoostClassifier().load_model(str(OUT/'model.cbm'))
    np.testing.assert_allclose(probabilities,reloaded.predict_proba(x['validation']),atol=1e-14,rtol=0)
    assert reloaded.feature_names_==features
    v1.save_predictions(OUT/'validation_predictions.csv',rows['validation'],probabilities,CLASSES)
    dump(OUT/'resolved_parameters.json',resolved);dump(OUT/'learning_history.json',model.get_evals_result())
    dump(OUT/'training_completion.json',dict(completed_utc=now(),fit_count=1,tree_count=int(model.tree_count_),best_iteration=int(model.best_iteration_),model_roundtrip_passed=True))
    evaluate()


def evaluate():
    protocol=verify_commitment();config=json.loads((OUT/'configuration.json').read_text())
    new=pd.read_csv(OUT/'validation_predictions.csv',float_precision='round_trip');old=pd.read_parquet(OUT/'baseline_validation_predictions.parquet')
    assert old.epic_id.tolist()==new.epic_id.tolist() and old.model_physical_target.tolist()==new.model_physical_target.tolist()
    y=new.model_physical_target.map(config['class_mapping']).to_numpy();mapping=config['class_mapping']
    a=old.predicted_class.map(mapping).to_numpy();b=new.predicted_class.map(mapping).to_numpy()
    results={name:v1.metrics(y,d[['probability__'+c for c in CLASSES]].to_numpy(),CLASSES) for name,d in [('v1',old),('augmented',new)]}
    for name,pred in [('v1',a),('augmented',b)]:results[name]['directed']=directed(y,pred)
    interval,draws=bootstrap(y,a,b,new.group_id.to_numpy(),protocol['bootstrap']['seed'],protocol['bootstrap']['replicates'])
    pd.DataFrame({'paired_directed_error_reduction':draws}).to_csv(OUT/'paired_group_bootstrap.csv',index=False)
    results['paired_interval']=interval
    results['directed_error_reduction']=results['v1']['directed']['mean_directed_error']-results['augmented']['directed']['mean_directed_error']
    results['gate']=gate(results['augmented']['directed'],results['v1']['directed'],results['augmented']['macro_f1'],protocol['development_gate']['macro_f1_min'],interval)
    paired=new[['epic_id','group_id','model_physical_target']].copy();paired['v1_prediction']=old.predicted_class;paired['augmented_prediction']=new.predicted_class
    paired['fix']=(a!=y)&(b==y);paired['regression']=(a==y)&(b!=y)
    paired['changed_wrong']=(a!=y)&(b!=y)&(a!=b)
    paired.to_csv(OUT/'paired_outcomes.csv',index=False)
    results['paired_changes']=dict(fixes=int(paired.fix.sum()),regressions=int(paired.regression.sum()),changed_wrong=int(paired.changed_wrong.sum()),
        per_true_class={c:dict(fixes=int(paired.loc[y==i,'fix'].sum()),regressions=int(paired.loc[y==i,'regression'].sum())) for i,c in enumerate(CLASSES)})
    dump(OUT/'metrics.json',results)
    lines=['# V1 plus frozen harmonic 2.1.0 supplementary experiment','',
        'The replacement proposal was amended before fitting because label-blind v2 depth availability was sparse. All 325 v1 predictors were retained; 12 fixed aggregate views per harmonic added 36 predictors, for 361 total. Exactly one augmented CatBoost configuration was fitted. All 1,071 training and 364 validation hosts were retained, including five training scientific-input failures.','',
        'The v1 recipe was unchanged: seed 20260908, CPU/four threads, depth 5, learning rate .05, L2 3, Bayesian bootstrap, training-derived Balanced weights, maximum 600 iterations, patience 75 on unweighted validation multiclass log loss, best iteration retained. Float64, infinities to NaN, CatBoost Min handling, no imputation or scaling, default argmax.','',
        '| Model | Macro-F1 | Balanced accuracy | Candidate→EB | EB→candidate | Candidate/EB→noise | Noise recall |','|---|---:|---:|---|---|---:|---:|']
    for name in ['v1','augmented']:
        m=results[name];d=m['directed'];lines.append(f"| {name} | {m['macro_f1']:.12f} | {m['balanced_accuracy']:.12f} | {int(d['candidate_to_eb_count'])}/258 ({d['candidate_to_eb_rate']:.4%}) | {int(d['eb_to_candidate_count'])}/66 ({d['eb_to_candidate_rate']:.4%}) | {int(d['candidate_eb_to_noise_count'])} | {int(d['true_noise_count'])}/40 ({d['noise_recall']:.2%}) |")
    lines+=['','| Model | Class | Precision | Recall | F1 | AP |','|---|---|---:|---:|---:|---:|']
    for name in ['v1','augmented']:
        for c,m in results[name]['per_class'].items():lines.append(f"| {name} | {c} | {m['precision']:.6f} | {m['recall']:.6f} | {m['f1']:.6f} | {m['average_precision']:.6f} |")
    lines+=['','Confusion matrices: rows actual, columns predicted; order candidate-like, EB/variable, noise/artifact.','']
    for name in ['v1','augmented']:lines += [name,'```text',*[str(r) for r in results[name]['confusion_matrix']],'```']
    change=results['paired_changes'];lines+=['',f"Paired correctness changes: {change['fixes']} fixes, {change['regressions']} regressions, {change['changed_wrong']} changed-but-still-wrong predictions. Full paired outcomes and per-true-class counts are saved.",'',
        f"Mean directed-error reduction: {100*results['directed_error_reduction']:.4f} percentage points. Paired whole-group bootstrap 95% interval: [{100*interval['reduction_ci_low']:.4f}, {100*interval['reduction_ci_high']:.4f}] percentage points ({interval['n_groups']} groups, {interval['usable_replicates']}/10,000 usable draws). These are paired outcome resamples, not model refits. An interval containing zero is inconclusive evidence of improvement, even if the numerical gate passes.",'',
        '| Development gate component | Passed |','|---|---|']
    for k,v in results['gate']['checks'].items():lines.append(f'| {k} | {v} |')
    lines+=['','| Partition | Distinct hosts | Primary in any harmonic | Secondary in any harmonic | Both in same harmonic | Separate secondary in any harmonic | Scientific-input failures |','|---|---:|---:|---:|---:|---:|---:|']
    for r in json.loads((OUT/'distinct_host_availability.json').read_text()):lines.append(f"| {r['partition']} | {r['hosts']} | {r['primary_any_harmonic']} | {r['secondary_any_harmonic']} | {r['both_same_harmonic']} | {r['separate_any_harmonic']} | {r['scientific_input_failure_hosts']} |")
    completion=json.loads((OUT/'training_completion.json').read_text())
    lines+=['',f"Retained trees: {completion['tree_count']} (best iteration, zero-based: {completion['best_iteration']}). No second configuration was attempted. Saved v1 predictions reproduced the exact baseline macro-F1; v1 was not retrained. Unknown status was kept as NaN, distinct from false; geometry draws, identifiers, free-text reasons, provenance and catalogue fields were not added as predictors.",'',
        'Depth envelopes are descriptive, not unconditional significance. Scientific periods were previously estimated from full hosts. These are exploratory validation results from post-test-informed development, not an independent performance claim. No test hosts or test predictions were loaded; opaque frozen-table checksums do not decode excluded records.','',
        'Conclusion: **'+results['gate']['conclusion']+'**.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    verify_commitment()
    dump(OUT/'artifact_hashes.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(dict(gate=results['gate'],reduction=results['directed_error_reduction'],interval=interval,paired_changes=change),indent=2),flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode=='train':train()
    elif mode=='report':evaluate()
    else:raise ValueError(mode)
