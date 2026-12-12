"""Contract and descriptive quality artifacts for the training-only v2 prototype."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


SUMMARY_FIELDS={
    'depth':'Median signed usable epoch depth in relative-flux units; positive is a dip.',
    'uncertainty':'Sample SD of group/time-block Poisson-bootstrap median depths, conditional on fitted geometry.',
    'ci_low':'2.5th percentile of the same nonempty block-bootstrap median depths.',
    'ci_high':'97.5th percentile of the same nonempty block-bootstrap median depths.',
    'n_epochs':'Number of usable individual event epochs, including negative-depth nondetections.',
    'n_blocks':'Number of distinct absolute group time blocks containing usable epochs.',
    'n_cadences':'Total occupied unique event cadences across usable epochs.',
    'coverage':'Mean event-window occupied coverage fraction across usable epochs.',
    'positive_fraction':'Fraction of usable epochs with strictly positive depth.',
    'reason':'no_usable_epochs; fewer_than_three_independent_blocks; too_few_nonempty_bootstrap_replicates; or empty on success. A reason about uncertainty does not invalidate the point depth.'}


def field_description(name):
    common={
        'epic_id':'Training host identifier; never a fit feature.', 'group_id':'Frozen shared-signal group identifier; controls common partitions and resampling only.',
        'period_role':'p_half, p, or 2p; exactly 0.5, 1, or 2 times saved scientific P.',
        'period_days':'Supplied harmonic period in days; never optimized.',
        'measurement_version':'Experimental measurement semantic version.',
        'input_cadences':'Finite unique input timestamps after block preprocessing and duplicate-time median.',
        'status':'measured = repeated fit candidate found; fallback_only = descriptive fallback geometry only; missing = invalid/insufficient input; input_failure = loader/runtime failure. Not physical validation.',
        'failure_reason':'Empty on measured success; otherwise specific missing input/period/fit or loader error.',
        'selection_stratum':'Training-only diagnostic selection stratum; never used by fitter.',
        'secondary_phase_separation':'Secondary minus primary phase modulo one, in [0,1).',
        'secondary_status':'Conservative held-data event-identity enum defined below; no catalogue or physical-class conclusion.',
        'primary_center_offset_phase':'Shortest signed fitted-primary minus old saved center in [-0.5,0.5); missing if primary fallback or old center unavailable.',
        'missingness_json':'JSON mapping of every missing field in this row to the component/failure reason references. Missing numeric data are NaN, never zero.',
        'old_center_phase':'Saved v1 label-blind harmonic event center, used only for comparison and offset.',
        'old_duration_days':'Saved v1 duration, potentially a v1 fallback, not necessarily a fitted width.',
        'old_primary_depth':'Unchanged saved v1 broad-window primary depth.',
        'old_secondary_depth':'Unchanged saved v1 broad-window half-phase secondary depth.',
        'old_secondary_snr':'Saved v1 secondary depth/scatter score; not fitted significance.',
        'old_odd_even_ratio':'Saved v1 smaller/larger absolute odd/even median depth ratio.',
        'old_window_days':'2*clip(1.6*old_duration/period,0.015,0.08)*period.',
        'old_on_v2_fit_depth':'Old center/window global-median depth remeasured on v2-preprocessed fit blocks; does not alter old artifact.',
        'old_on_v2_held_depth':'Same old center/window depth on v2-preprocessed held blocks; old geometry itself was not held-epoch fitted.',
        'width_to_old_window':'Used v2 width divided by old broad measurement-window width; includes explicitly flagged fallbacks.',
        'width_to_old_duration':'Used v2 width divided by saved v1 event duration; includes explicitly flagged fallbacks.',
        'held_depth_minus_old_on_v2':'New held-primary local-baseline depth minus old broad-window depth on the same v2-preprocessed held data.'}
    if name in common:return common[name]
    for split in ['fit','held']:
        for event in ['primary','secondary','odd','even']:
            prefix=split+'_'+event+'_'
            if name.startswith(prefix):return f'{split} subset; {event} '+SUMMARY_FIELDS[name[len(prefix):]]
    event_fields={
        'fit_supported':'True if a positive repeated fitting candidate was found; no claim of held-data support.',
        'center_phase':'Used absolute-time phase in [0,1), including fallback geometry.',
        'width_days':'Used full event-window width in days, including fallback geometry.',
        'fitted_center_phase':'Fitted center if supported; NaN on fallback.',
        'fitted_width_days':'Fitted grid width if supported; NaN on fallback.',
        'fallback_used':'True when no eligible positive repeated fitting candidate exists.',
        'fallback_reason':'Empty, or no_positive_repeated_fit_candidate.',
        'width_at_grid_edge':'Used width equals shortest grid width or longest period-eligible grid width (or no eligible grid exists). Signals unresolved/censored width.',
        'expected_epochs':'All predicted event centers between the first and last input timestamps, including gaps, block-boundary exclusions and nondetections.',
        'usable_epoch_fraction':'Usable epochs divided by expected epochs across fit and held.',
        'left_coverage':'Mean left-sideband occupied fraction over ALL expected epochs, including failed/gap epochs.',
        'right_coverage':'Mean right-sideband occupied fraction over ALL expected epochs, including failed/gap epochs.',
        'held_minus_fit_depth':'Held median epoch depth minus fit median epoch depth in relative flux.',
        'held_to_fit_depth_ratio':'Held median depth divided by positive fit median depth; NaN when fit depth is nonpositive/unavailable.'}
    for event in ['primary','secondary']:
        prefix=event+'_'
        if name.startswith(prefix):return event+' '+event_fields[name[len(prefix):]]
    raise KeyError('Undocumented measurement field: '+name)


EPOCH_FIELDS={
    'epoch':'Integer k for primary center (k+primary_phase)*P. Secondary uses the same primary-cycle index with positive modulo-one separation.',
    'epoch_time_days':'Predicted center in absolute input time units (BKJD for these stored K2 inputs).',
    'block_id':'floor(epoch_time_days/8), common across every host in group and all harmonics.',
    'split':'fit or held from group/block hash; independent of flux, label, period role and provenance.',
    'parity':'odd/even of primary-cycle integer k; no separate recentering for parity.',
    'occupied_cadences':'Count of finite unique cadences inside +/-width/2 after other-event masking.',
    'left_cadences':'Count in [-2*width,-width] around event, excluding other event.',
    'right_cadences':'Count in [width,2*width] around event, excluding other event.',
    'coverage':'min(1,occupied_cadences*median_positive_cadence/width).',
    'left_coverage':'min(1,left_cadences*median_positive_cadence/width).',
    'right_coverage':'min(1,right_cadences*median_positive_cadence/width).',
    'depth':'Median of local straight-line sideband baseline minus event flux; NaN on any coverage/boundary failure.',
    'usable':'True only with >=2 event cadences, >=3 on each side, all coverage fractions >=0.5, and full +/-2width interval inside one group time block.',
    'failure_reason':'Pipe-delimited window_crosses_group_block, insufficient_event_cadences, insufficient_sidebands, poor_coverage; empty on success.',
    'event':'primary or proposed secondary; not a physical class.',
    'epic_id':'Training host key.', 'group_id':'Shared-signal group key.', 'period_role':'p_half, p or 2p.'}


def write_reports(out,d,epochs,selected,config):
    schema={c:field_description(c) for c in d.columns}
    (out/'measurement_schema.json').write_text(json.dumps(dict(measurements=schema,epochs=EPOCH_FIELDS),indent=2)+'\n')
    lines=['# Experimental harmonic measurement contract 2.0.0','',
           '**Proposed, not frozen.** Only training IDs are loaded. The motivation is post-test-informed through the completed error-analysis report; validation outcomes were not re-evaluated. No labels/catalogue/provenance enter this fitter.','',
           'Scientific P is supplied from the existing label-blind table. The only periods measured are P/2, P, 2P. No optimization, catalogue substitution, label-based tie or fallback is permitted. The old center is used only for a reported offset.','',
           '## Preprocessing and group independence','',
           'Read the exact selected training FITS paths. Flux column priority is FLUX, PDCSAP_FLUX, SAP_FLUX. Keep finite quality-zero cadences; missing QUALITY means no available quality mask and is recorded in the source manifest. There is no quality relaxation fallback. Median-bin short cadence (<0.01 d) at an absolute-zero grid of 29.4244 minutes. Each source is separately normalized with existing K2SNR within each group time block, further split at gaps >0.5 d; pieces with <20 cadences are dropped. Combine overlapping products by median at identical timestamps. Time origin is the stored K2 TIME (BKJD); no catalogue epochs.','',
           'Blocks are floor(time/8 d), not host-local numbering. SHA256(seed|group_id|partition|block), first eight bytes big-endian, modulo 3 equal to zero assigns held, otherwise fit. Every member of a group and every harmonic uses the same absolute partition. Fitting uses only fit cadences at least 0.8 d from block edges. Local measurement intervals crossing a block boundary are invalidated. Preprocessing never crosses a block boundary. No held flux enters fitting; original supplied scientific P was obtained previously from the full host, so held checks are conditional on that period, not independent period discovery.','',
           '## Fitting, depths and fallbacks','',
           'Bin fit flux into 4096 circular phase bins. At each eligible fixed grid width (<=0.15P), score each centered box as minus the sum of residual flux divided by sqrt(occupied count), requiring >=4 pooled cadences. Select up to six positive local maxima per width, masking one width around each. Require >=2 usable fit epochs, median local epoch depth >0 and at least 60% positive epochs. Round scores/depths to 12 decimals for ordering. Within overlapping event windows choose maximum box score, then smaller width, then smaller phase. Rank resulting distinct events by median fit depth, then smaller width and phase; the deepest is primary.','',
           'The deepest remaining candidate separated from primary by >2*(primary_width+candidate_width) is the proposed secondary. Its phase need not be 0.5. Local sidebands explicitly mask the other event window. The returned epoch depths use a straight line between left and right median flux at their median times, subtracting event flux and taking the median. Negative epoch depths are retained. Parity is counted from the same primary ephemeris in both subsets. The period and epoch grid are never shifted to improve parity coverage.','',
           'Primary fallback is center phase 0, width min(0.081736 d,0.15P); secondary fallback is primary+0.5 with primary width. Fallback fits are explicitly NaN, while used geometry and descriptive depths remain available. They do not assert detected events. Invalid periods or fewer than 20 finite cadences produce missing status; I/O/preprocessing failures produce input_failure. Gaps and absent parity become missing values, not zero depths. This finite box-width grid is an experimental approximation, not an ingress/egress or physical transit fit.','',
           '## Uncertainty and secondary interpretation','',
           'For each fit/held primary, secondary and primary-parity subset, resample WHOLE absolute time blocks with independent Poisson(1) multiplicities, 256 replicates. PCG64 generator for each block is seeded by SHA256(seed|group_id|bootstrap|block), first eight bytes. The same group/block multiplicities are reused for all epochs, harmonics and group members. Compute the median with each epoch repeated by its block weight. Require >=3 distinct blocks and >=80% nonempty replicates; otherwise uncertainty/interval is NaN. Report bootstrap SD and 2.5/97.5 percentiles. These intervals describe block variability conditional on selected geometry; they omit geometry/search uncertainty and do not establish physical credibility. No population-level host bootstrap is performed.','',
           'Secondary statuses: unsupported_fit if no repeated fit candidate; unresolved_held_uncertainty if either held-primary/secondary interval unavailable; unsupported_held_depth if either lower bound <=0; repeated_primary_or_equal_depth_binary_ambiguous if phase separation is within 0.03 of 0.5, depths differ by <=20% of their maximum or their intervals overlap, and widths are within a factor 1.5; unresolved_event_identity for remaining half-phase cases with overlapping intervals; otherwise separate_event_supported_photometrically. This final status only supports a repeated distinct dip. It cannot establish an EB secondary, exclude a blend or distinguish equal-depth binaries from a primary repeated at half the period.','',
           '## Every measurement-table field','', '| Field | Definition |','|---|---|']
    lines += [f'| `{c}` | {description} |' for c,description in schema.items()]
    lines += ['', '## Every epoch-table field','', '| Field | Definition |','|---|---|']
    lines += [f'| `{c}` | {description} |' for c,description in EPOCH_FIELDS.items()]
    lines += ['', '## Reproduction and hashes','',
              '```powershell','.venv/Scripts/python.exe -m unittest tests.test_phase2_harmonic_measurements_v2 -v',
              '.venv/Scripts/python.exe scripts/prototype_phase2_harmonics_v2.py','```','',
              'The first generation requires a nonexistent output directory. To reproduce in the same experimental directory use `--overwrite-experimental`; only that fixed v2 path is written. `artifact_hashes.json` records every delivered artifact (except itself), relevant source/config/split-policy hashes, and runtime versions. Exact selected training FITS hashes are in `training_source_manifest.json`. The filtered training diagnostic snapshot is hashed instead of reading/hashing non-training rows of the combined source table. The old diagnostic implementation is read/hashed as code only; its population-running entry point is never imported or executed.']
    (out/'MEASUREMENT_CONTRACT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    distributions=[]
    fields=['primary_center_offset_phase','width_to_old_window','width_to_old_duration',
            'primary_usable_epoch_fraction','secondary_usable_epoch_fraction','primary_left_coverage','primary_right_coverage',
            'fit_primary_depth','held_primary_depth','old_primary_depth','old_on_v2_held_depth','held_depth_minus_old_on_v2',
            'held_primary_n_epochs','held_primary_n_blocks','held_primary_coverage','held_primary_uncertainty',
            'fit_odd_n_epochs','fit_even_n_epochs','held_odd_n_epochs','held_even_n_epochs']
    for role,g in d.groupby('period_role'):
        for field in fields:
            x=pd.to_numeric(g[field],errors='coerce').dropna()
            distributions.append(dict(period_role=role,field=field,rows=len(g),available=len(x),missing=len(g)-len(x),
                                      q25=x.quantile(.25),median=x.median(),q75=x.quantile(.75),minimum=x.min(),maximum=x.max()))
    pd.DataFrame(distributions).to_csv(out/'quality_distributions.csv',index=False)
    counts=[]
    for role,g in d.groupby('period_role'):
        counts.append(dict(period_role=role,hosts=len(g),groups=g.group_id.nunique(),
                           primary_fallback=int(g.primary_fallback_used.fillna(True).sum()),
                           secondary_fallback=int(g.secondary_fallback_used.fillna(True).sum()),
                           primary_width_grid_edge=int(g.primary_width_at_grid_edge.fillna(False).sum()),
                           primary_held_depth_available=int(g.held_primary_depth.notna().sum()),
                           primary_held_uncertainty_available=int(g.held_primary_uncertainty.notna().sum()),
                           secondary_held_uncertainty_available=int(g.held_secondary_uncertainty.notna().sum()),
                           no_held_odd=int(g.held_odd_n_epochs.fillna(0).eq(0).sum()),
                           no_held_even=int(g.held_even_n_epochs.fillna(0).eq(0).sum()),
                           centre_shift_gt_005=int(g.primary_center_offset_phase.abs().gt(.05).sum())))
    pd.DataFrame(counts).to_csv(out/'quality_counts.csv',index=False)
    d.groupby(['period_role','secondary_status'],dropna=False).size().rename('n').reset_index().to_csv(out/'secondary_status_counts.csv',index=False)
    if len(epochs):epochs.groupby(['period_role','event','failure_reason'],dropna=False).size().rename('n').reset_index().to_csv(out/'epoch_failure_counts.csv',index=False)
    examples=selected.groupby('selection_stratum',sort=True).head(2)[['epic_id','group_id','selection_stratum']].copy()
    examples['plot']=examples.epic_id.map(lambda x:'examples/'+x+'.png')
    examples.to_csv(out/'focused_examples.csv',index=False)
    table=pd.DataFrame(counts)
    report=['# Training-only quality report — experimental v2.0.0','',
            f'{len(selected)} training hosts in {selected.group_id.nunique()} complete shared-signal groups; {len(d)} harmonic rows. '
            'The sample is enriched by OLD label-blind diagnostic strata (8 each: broad-window dilution, phase boundary, weak parity, 2P secondary score), then up to two shared groups and a hash fill to 48 groups. It is not population-representative. No labels, validation predictions or test data were loaded.','',
            'The earlier test weakness motivated this work through the completed report. No validation outcomes were revisited beyond that supplied methodological context. No models were trained and no performance metrics were evaluated.','',
            '## Coverage and reliability counts','',
            '| Harmonic | Hosts | Primary fallback | Secondary fallback | Width at grid edge | Held depth available | Held uncertainty available | No held odd / even | Center shift >0.05 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in counts:report.append(f"| {r['period_role']} | {r['hosts']} | {r['primary_fallback']} | {r['secondary_fallback']} | {r['primary_width_grid_edge']} | {r['primary_held_depth_available']} | {r['primary_held_uncertainty_available']} | {r['no_held_odd']} / {r['no_held_even']} | {r['centre_shift_gt_005']} |")
    report += ['', 'Full counts, quartiles, ranges and missingness are in [quality_distributions.csv](quality_distributions.csv). '
               'Coverage is occupied cadence fraction, not detection probability. All predicted epochs, including inter-campaign gaps and excluded block-boundary windows, remain in the epoch table. '
               'The old/new comparison includes saved old depths and old windows recomputed on the same v2-preprocessed held blocks. Changes relative to saved v1 combine preprocessing, centering, width and baseline effects; they cannot be attributed solely to width.',
               '', '## Proposed secondary support','', '| Harmonic | Status | Rows |','|---|---|---:|']
    for (role,status),g in d.groupby(['period_role','secondary_status'],dropna=False):report.append(f'| {role} | {status} | {len(g)} |')
    old_high=d[d.old_secondary_snr.ge(3)]
    report += ['',f'Of {len(old_high)} harmonic rows with old secondary score >=3, '
               f'{int(old_high.secondary_status.ne("separate_event_supported_photometrically").sum())} do not obtain distinct-event support under the proposed held-epoch rule. '
               'This includes unresolved uncertainty and equal-event ambiguity, not just evidence of absence. See per-row reasons.',
               '', '## Focused examples','']
    for _,r in examples.iterrows():report.append(f'- [{r.epic_id}]({r["plot"]}): {r.selection_stratum}; chosen before fitting by group hash within stratum.')
    report += ['', 'Examples are training-only. A stratum describes the old diagnostic trigger; it does not guarantee the proposed mechanism is real. '
               'Plots show three supplied harmonics, fit/held cadences, old broad windows and v2 widths. Lower panels explicitly use a quantile-limited y view. '
               'The synthetic unit test for doubled primary events provides a known-truth alias example; observational equality alone cannot establish physical event identity.',
               '', '## Freeze decision','',
               '**Configuration remains proposed, not frozen.** Determinism and held-fit isolation are tested. Training availability, width censoring and individual examples must be assessed before a reliability freeze. '
               'The finite box grid and conditional bootstrap do not model geometry uncertainty. The final assessment and precise remaining defect, if any, are recorded in FREEZE_ASSESSMENT.md after reviewing these training outputs. '
               'No validation measurements have been generated.',
               '', 'Commands and every field/fallback are in [MEASUREMENT_CONTRACT.md](MEASUREMENT_CONTRACT.md). '
               'Training epochs are in `training_epochs.parquet`; measurements are supplied in CSV and Parquet. '
               'All resampling operates on group-shared absolute blocks, not independently on cadences or hosts. Descriptive host counts are not independent-sample significance claims.']
    (out/'TRAINING_QUALITY_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    synthetic_examples(out)
    available=int(d.held_primary_uncertainty.notna().sum())
    reversed_depth=int((d.primary_fit_supported & d.held_primary_depth.le(0)).sum())
    edges=int(d.primary_width_at_grid_edge.sum())
    assessment=f'''# Freeze assessment — 2.0.0 experimental

**Do not freeze this configuration for validation generation yet.** The implementation is deterministic and the training-only prototype is complete. V1 and all evaluation artifacts remain untouched.

The precise remaining reliability defect is that **uncertainty is conditional on a single selected center/width and a single group-block split**. The bootstrap does not refit geometry or account for selecting a positive event from many phase/width candidates. It therefore measures epoch-depth variability but cannot certify that the fitted event geometry itself is stable. A finite conditional interval must not be promoted to an unconditional event-significance estimate.

Training evidence: primary held-depth uncertainty is available in only **{available}/{len(d)}** harmonic rows; **{reversed_depth}** fit-supported rows have nonpositive held-primary depth. **{edges}/{len(d)}** used primary widths sit at a grid edge. These observations do not prove a particular host is noise or wrongly labeled, but they prevent a reliability claim for this proposed contract. Missing held epochs at long periods are often an information limit, not an exception that should be filled with zero or a catalogue period.

The next targeted training-only change should propagate geometry uncertainty with a deterministic, group-shared block resampling/cross-fitting scheme: refit center and width in each fitting draw, measure exclusively on its excluded blocks, record center/width dispersion and event-identity switches, and abstain explicitly when independent held support is inadequate. Test coverage/calibration with injected known events and null controls across sparse epochs and phase boundaries before freezing. Do not relax the three-independent-block rule merely to improve availability. This additional work is proposed, not performed in this task.

Already resolved implementation defects: no-predicted-epoch inputs now return explicit empty measurements; short-cadence binning is split at group time-block boundaries before medians, so raw fit/held cadences cannot mix; tests cover both. There is no known remaining nondeterminism or held-flux dependency in fitted geometry under the implemented preprocessing contract.

Known-truth [synthetic controls](synthetic_controls.csv) and [plots](synthetic_controls.png) cover old-window dilution, a boundary-crossing event, absent odd epochs, and a single primary repeated at twice its physical period. Training [focused examples](focused_examples.csv) illustrate the same review categories without asserting their catalogue interpretation. Equal-depth half-cycle events remain explicitly ambiguous, since photometry alone cannot distinguish repeated primaries from equal-depth binaries.

The proposed configuration is saved in `proposed_configuration.json` with `status=proposed_not_frozen`. No validation generation, classifier training, label change, or test-set opening is authorized by this assessment.
'''
    (out/'FREEZE_ASSESSMENT.md').write_text(assessment,encoding='utf-8')


def synthetic_examples(out):
    """Known-truth measurement controls, separate from all astronomical host rows."""
    import matplotlib.pyplot as plt
    from src.Classifiers.K2.ExperimentalV2.harmonic_measurements import Config,measure_harmonic,circular_delta
    cfg=Config()
    cases=[('narrow_dilution',12.,.4,.081736,1.,False),
           ('phase_boundary',2.31,.99,.081736,1.,False),
           ('missing_odd_epochs',2.31,.2,.081736,1.,True),
           ('doubled_repeated_primary',2.31,.2,.081736,2.,False)]
    records=[]
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,(name,true_p,true_phase,width,factor,remove_odd) in zip(axes.flat,cases):
        t=np.arange(0,240,.010217)
        y=np.random.default_rng(81).normal(0,.00015,len(t))
        y[np.abs(circular_delta(t/true_p,true_phase))*true_p<width/2]-=.01
        if remove_odd:
            keep=np.floor(t/true_p-true_phase+.5).astype(int)%2==0;t,y=t[keep],y[keep]
        period=true_p*factor;old_center=true_phase/factor
        r,_=measure_harmonic(t,y,period,'synthetic_known_truth',old_center=old_center,cfg=cfg)
        oldhalf=np.clip(1.6*width/period,.015,.08)
        oldphase=circular_delta(t/period,old_center)
        olddepth=float(np.median(y[np.abs(oldphase)>=min(.45,oldhalf*3)])-np.median(y[np.abs(oldphase)<=oldhalf]))
        records.append(dict(case=name,true_period_days=true_p,supplied_period_days=period,true_phase=true_phase,
                            true_width_days=width,true_depth=.01,old_broad_depth=olddepth,
                            fitted_phase=r['primary_center_phase'],fitted_width_days=r['primary_width_days'],
                            held_depth=r['held_primary_depth'],held_odd_epochs=r['held_odd_n_epochs'],
                            held_even_epochs=r['held_even_n_epochs'],secondary_status=r['secondary_status']))
        ax.scatter(oldphase,y,s=1,alpha=.12)
        ax.axvspan(-oldhalf,oldhalf,color='red',alpha=.1,label='old broad window')
        offset=float(circular_delta(r['primary_center_phase'],old_center));half=r['primary_width_days']/period/2
        for x in [offset-1,offset,offset+1]:ax.axvspan(x-half,x+half,color='orange',alpha=.3)
        ax.set_xlim(-.5,.5);ax.set_title(name+'\n'+r['secondary_status'],fontsize=9)
        ax.set_xlabel('Phase from known primary');ax.set_ylabel('Synthetic residual flux')
    fig.suptitle('SYNTHETIC CONTROLS — no astronomical labels or evaluation partitions')
    fig.savefig(out/'synthetic_controls.png',dpi=140);plt.close(fig)
    pd.DataFrame(records).to_csv(out/'synthetic_controls.csv',index=False)
