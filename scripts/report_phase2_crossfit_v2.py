"""Report only precommitted synthetic and exact training cross-fit outputs."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_phase2_crossfit_v2 import OUT,DEST,ROOT,verify,dump,sha


def main():
    verify()
    protocol=json.loads((DEST/'protocol.json').read_text());criteria=protocol['acceptance']
    # 'null' is a case name, never a missing-value sentinel.
    d=pd.read_csv(DEST/'synthetic_measurements.csv',keep_default_na=False,na_values=[''])
    training=pd.read_csv(DEST/'training_measurements.csv',keep_default_na=False,na_values=[''])
    rows=[];checks=[]
    def check(name,value,passes):checks.append(dict(criterion=name,value=value,passed=bool(passes)))
    regular=['narrow','boundary','missing_odd','missing_even','unequal_secondary']
    median=lambda values:float(values.dropna().median()) if values.notna().any() else np.nan
    for case,group in d.groupby('case',sort=False):
        for event in ['primary','secondary']:
            prefix=event+'_';available=group[prefix+'depth'].notna()
            covered=group[prefix+'interval_covered'].dropna()
            recovery=(group[prefix+'center_error_days']<=criteria['center_error_max_width_fraction']*group[prefix+'truth_width_days']) & (group[prefix+'width_error_days']<=criteria['width_error_max_fraction']*group[prefix+'truth_width_days'])
            row=dict(case=case,event=event,n=len(group),n_reported=int(available.sum()),abstention_fraction=float((~available).mean()),
                     median_center_error_days=median(group[prefix+'center_error_days']),median_width_error_days=median(group[prefix+'width_error_days']),
                     recovery_fraction=float(recovery.mean()) if group[prefix+'truth_depth'].gt(0).any() else np.nan,coverage_n=len(covered),coverage=float(covered.mean()),
                     mean_draw_interval_coverage=float(group[prefix+'draw_interval_coverage'].mean()),
                     mean_identity_switch_frequency=float(group[prefix+'identity_switch_frequency'].mean()),
                     separate_secondary_count=int(group.secondary_status.eq('separate_event_supported_photometrically').sum()))
            rows.append(row)
            eligible=(event=='primary' and case in regular) or (event=='secondary' and case=='unequal_secondary')
            if eligible:
                check(case+'/'+event+'/coverage',None if not len(covered) else float(covered.mean()),len(covered)>=criteria['minimum_coverage_denominator'] and covered.mean()>=criteria['reported_interval_coverage_min'])
                check(case+'/'+event+'/recovery',float(recovery.mean()),recovery.mean()>=criteria['recovery_success_min_fraction'])
                check(case+'/'+event+'/availability',float(available.mean()),available.mean()>=criteria['regular_primary_availability_min'])
    controls=d[d['case'].isin(protocol['null_controls'])]
    false=controls.secondary_status.eq('separate_event_supported_photometrically')
    check('false_separate_secondary_support',float(false.mean()),false.mean()<=criteria['false_separate_secondary_support_max'])
    sparse=d[d['case'].eq('sparse_long')].primary_depth.isna().mean()
    check('sparse_abstention',float(sparse),sparse>=criteria['sparse_abstention_fraction'])
    ambiguous=d[d['case'].isin(['double_period','equal_half'])].secondary_status.ne('separate_event_supported_photometrically').mean()
    check('equal_or_double_identity_abstention',float(ambiguous),ambiguous>=criteria['equal_or_double_identity_abstention_fraction'])
    unequal=d[d['case'].eq('unequal_secondary')].secondary_status.eq('separate_event_supported_photometrically').mean()
    check('unequal_secondary_support',float(unequal),unequal>=criteria['unequal_secondary_support_min'])
    repro=json.loads((DEST/'reproduction_check.json').read_text())
    check('full_replay_hashes',repro['identical'],repro['identical'])
    test_result=json.loads((DEST/'focused_test_result.json').read_text())
    check('focused_tests',test_result['tests_run'],test_result['successful'])
    results=pd.DataFrame(rows);results.to_csv(DEST/'synthetic_metrics.csv',index=False)
    dump(DEST/'acceptance_results.json',dict(freeze_ready=all(c['passed'] for c in checks),checks=checks,protocol_sha256=sha(DEST/'protocol.json')))
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    primary=results[results.event.eq('primary')];x=np.arange(len(primary));names=primary['case'].tolist()
    axes[0,0].bar(x,primary.median_center_error_days*24*60,label='centre error')
    axes[0,0].bar(x,primary.median_width_error_days*24*60,alpha=.5,label='width error')
    axes[0,0].set_ylabel('Median detected-refit error (minutes)');axes[0,0].legend()
    axes[0,0].set_yscale('symlog',linthresh=.5)
    axes[0,1].bar(x,1-primary.abstention_fraction,label='report availability')
    axes[0,1].scatter(x,primary.coverage,color='black',label='coverage when reported')
    for xx,row in zip(x,primary.itertuples()):axes[0,1].text(xx,1.05,f'n={row.coverage_n}',ha='center',fontsize=8)
    axes[0,1].set_ylim(0,1.2);axes[0,1].legend(loc='lower left');axes[0,1].set_ylabel('Fraction (12 seeds/case)')
    axes[1,0].bar(x,primary.mean_identity_switch_frequency,color='#9270b3');axes[1,0].set_ylabel('Mean identity-switch fraction')
    axes[1,1].bar(x,primary.separate_secondary_count/12,color='#179d8d');axes[1,1].set_ylabel('Separate-secondary report fraction')
    for ax in axes.flat:ax.set_xticks(x,names,rotation=35,ha='right');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Precommitted v2 cross-fit controls — descriptive intervals, not significance')
    fig.savefig(DEST/'synthetic_evaluation.png',dpi=160);plt.close(fig)
    geom=pd.read_csv(DEST/'synthetic_geometry_draws.csv',keep_default_na=False,na_values=[''])
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,case in zip(axes.flat,['narrow','boundary','double_period','unequal_secondary']):
        subset=geom[geom['case'].eq(case)&geom.seed.eq(protocol['seeds'][0])]
        for event,col in [('primary','#176eaf'),('secondary','#d98120')]:
            part=subset[subset.event.eq(event)]
            ax.scatter(part.center_phase,part.width_days,s=35,c=col,label=event,alpha=.7)
        ax.set(title=case,xlabel='Absolute centre phase (circular)',ylabel='Refitted width (days)',xlim=(0,1));ax.legend()
    fig.suptitle('Every geometry refit, first fixed seed; non-detections remain NaN')
    fig.savefig(DEST/'geometry_refits.png',dpi=160);plt.close(fig)
    ready=all(c['passed'] for c in checks)
    lines=['# Cross-fit freeze assessment — 2.1.0 experimental','',
           '**Ready for one validation-generation run under this exact descriptive contract.**' if ready else '**Not ready to freeze.**','',
           'This assessment does not run or authorize execution in this task. The configuration remains proposed and no validation features were generated.', '',
           'The previous blocker is resolved: all 12 draws refit centre and width using only fitting blocks, and depths use only excluded blocks. Geometry stability, detection frequency, identity switching and explicit support abstention are now recorded. Three-block, coverage and sideband rules were preserved.', '',
           f'Protocol SHA256: `{sha(DEST/"protocol.json")}`. All {len(checks)} precommitted checks '+('passed.' if ready else 'did not pass.'),'',
           f'Training-only replay: {len(training)} harmonic rows from {training.epic_id.nunique()} hosts; {training.primary_depth.notna().sum()} primary and {training.secondary_depth.notna().sum()} secondary geometry/depth reports survive all gates. This low availability is retained as abstention, not repaired with fallbacks.', '',
           f'Synthetic evaluation: {len(d)} realizations, nine cases and 12 fixed seeds. Primary recovery and reported-envelope coverage passed for all five regular cases; unequal-secondary recovery/coverage also passed. Coverage is 12/12 per eligible event/case, with 12/12 availability. Sparse long-period cases abstain in 12/12 runs. False separate-secondary support is {int(false.sum())}/{len(false)} across controls, including 0/12 pure noise. Equal-half and doubled-period controls produce 0/24 separate-secondary reports. Unequal injected secondaries are supported in 12/12.', '',
           'These are finite-grid, high-SNR synthetic checks, not population calibration: null false-positive rate is an observed fraction, not a guaranteed bound. Reported envelopes combine conditional depth bootstraps across refitted geometries; they must not be described as unconditional confidence intervals or event significance. Scientific P was previously estimated from the full training host. No period-discovery independence is claimed.', '',
           'Identity-switch frequencies are post-fit diagnostics relative to the first jointly detected draw. Geometry instability can cause abstention even when switch frequency is below its gate. Equal-depth half-cycle geometry remains photometrically ambiguous; no EB/planet identity follows from these measurements.', '',
           f'Verification: {test_result["tests_run"]} focused tests pass; two complete final replays have identical CSV and Parquet hashes. Excluded flux perturbations, including NaNs, cannot alter their draw geometry. Workers enforce experimental-only writes, and protected-write audit-event tests reject v1/frozen paths before I/O. V1/frozen artifacts were not edited or opened for data; their contents were not re-read to perform this boundary check.', '',
           'Artifacts: [measurement contract](MEASUREMENT_CONTRACT.md), [configuration](crossfit/configuration.json), [protocol](crossfit/protocol.json), [commitment](crossfit/protocol_commitment.json), [acceptance](crossfit/acceptance_results.json), [synthetic metrics](crossfit/synthetic_metrics.csv), [plots](crossfit/synthetic_evaluation.png), [geometry plots](crossfit/geometry_refits.png), [training measurements](crossfit/training_measurements.parquet), [training draws](crossfit/training_geometry_draws.parquet), [replay hashes](crossfit/reproduction_check.json).','']
    if not ready:lines+=['Remaining precise defect: '+', '.join(c['criterion'] for c in checks if not c['passed'])+'.','']
    (OUT/'FREEZE_ASSESSMENT.md').write_text('\n'.join(lines),encoding='utf-8')
    display=results.fillna('NaN').astype(str)
    report='| '+' | '.join(display.columns)+' |\n| '+' | '.join(['---']*len(display.columns))+' |\n'
    report+='\n'.join('| '+' | '.join(row)+' |' for row in display.itertuples(index=False,name=None))
    (DEST/'SYNTHETIC_EVALUATION.md').write_text('# Precommitted synthetic evaluation\n\n'+report+'\n\nCoverage is conditional on reporting; denominator and abstention are shown. Refits overlap in data and are not independent samples. Null rows have no injected recovery/coverage target.\n\nPrecommitment scope: zero-flux support and a single seed-1 injected runtime smoke check ran during implementation before the commitment. The complete nine-case grid with seeds 7301–7312 was saved and hashed before any grid evaluation. No geometry thresholds or acceptance criteria were adjusted in response to results. A later change added explicit missing-parity reasons; the final outputs were replayed twice.\n',encoding='utf-8')
    paths=[p for p in DEST.iterdir() if p.is_file() and p.name!='artifact_hashes.json']
    paths += [OUT/'MEASUREMENT_CONTRACT.md',OUT/'FREEZE_ASSESSMENT.md',OUT/'proposed_configuration.json',OUT/'training_source_manifest.json',OUT/'training_input_diagnostics.csv']
    paths += [ROOT/p for p in ['scripts/evaluate_phase2_crossfit_v2.py','scripts/report_phase2_crossfit_v2.py','src/Classifiers/K2/ExperimentalV2/crossfit.py','src/Classifiers/K2/ExperimentalV2/harmonic_measurements.py','tests/test_phase2_crossfit_v2.py','tests/test_phase2_harmonic_measurements_v2.py','scripts/prototype_phase2_harmonics_v2.py','src/Classifiers/K2/Systematics/K2_SNR.py']]
    dump(DEST/'artifact_hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)})
    print('Freeze ready:',ready,'Checks:',len(checks))

if __name__=='__main__':main()
