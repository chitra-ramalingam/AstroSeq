"""Read-only validation error analysis; never loads models or test artifacts.

Run: .venv/Scripts/python.exe scripts/analyze_phase2_candidate_eb_v1.py
Only the named analysis output directory is written. No scientific period search,
prediction, training, event detection, or full-population generation is performed.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.Classifiers.K2.Systematics.K2_SNR import K2SNR

BASE = ROOT / 'experiments/phase2/baseline_v1'
OUT = ROOT / 'experiments/phase2/baseline_v1_candidate_eb_analysis'
C = 'candidate_like'
E = 'false_positive_eb_or_variable'
N = 'reject_as_noise_or_artifact'
CLASSES = [C, E, N]
SHORT = {C: 'candidate', E: 'EB', N: 'noise'}
SEED = 20260908
READS = []


def record(path, mode):
    path = Path(path)
    label = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    READS.append({'path': label, 'scope': mode})


def filtered_parquet(path, ids, columns=None):
    path = ROOT / path
    record(path, 'Parquet predicate: validation epic_id only')
    return pd.read_parquet(path, columns=columns, filters=[('epic_id', 'in', list(ids))])


def filtered_csv(path, ids):
    # CSV has no predicate pushdown: retain only known validation IDs while streaming.
    path = ROOT / path
    record(path, 'CSV streamed; retain validation IDs only; no other host inspected/exported')
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return pd.DataFrame(row for row in csv.DictReader(stream) if row['epic_id'] in ids)


def save(frame, name):
    frame.to_csv(OUT / name, index=False)


def numeric(x):
    return pd.to_numeric(x, errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)


def delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.sign(x[:, None] - y[None, :]).mean()) if len(x) and len(y) else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'review_plots').mkdir(exist_ok=True)
    (OUT / 'audit_context').mkdir(exist_ok=True)
    predictions = {}
    for model in ['full', 'diagnostics_only', 'cnn_representation_only']:
        path = BASE / (model + '_catboost') / 'validation_predictions.csv'
        record(path, 'saved validation predictions only')
        predictions[model] = pd.read_csv(path)
    d = predictions['full'].rename(columns={
        x: 'full__' + x for x in predictions['full'] if x.startswith(('predicted_', 'probability__'))})
    ids = set(d.epic_id)
    assert not d.epic_id.duplicated().any()
    for model, p in predictions.items():
        assert set(p.epic_id) == ids and not p.epic_id.duplicated().any()
        if model == 'full':
            continue
        aligned = d[['epic_id', 'group_id', 'model_physical_target']].merge(p, on='epic_id', validate='one_to_one')
        assert aligned.group_id_x.equals(aligned.group_id_y)
        assert aligned.model_physical_target_x.equals(aligned.model_physical_target_y)
        cols = ['epic_id'] + [c for c in p if c.startswith(('predicted_', 'probability__'))]
        d = d.merge(p[cols].rename(columns={c: model+'__'+c for c in cols if c != 'epic_id'}), on='epic_id', validate='one_to_one')
    features = json.loads((BASE / 'full_catboost/features.json').read_text())
    record(BASE / 'full_catboost/features.json', 'locked feature names; no model loaded')
    science_cols = features + ['validation_period_source', 'period_confirmation_reason']
    f = filtered_parquet('data/phase2/phase2_full1798_feature_table.parquet', ids, ['epic_id'] + science_cols)
    assert set(f.epic_id) == ids
    d = d.merge(f, on='epic_id', validate='one_to_one')
    for col in features:
        d[col] = numeric(d[col])
    d = d.copy()
    d['cohort'] = d.model_physical_target.map(SHORT) + '_to_' + d.full__predicted_class.map(SHORT)
    d['period_available'] = d.validation_period_days.gt(0) & np.isfinite(d.validation_period_days)
    diag = [c for c in features if not c.startswith(('cnn_', 'missing__'))]
    d['diagnostic_missing_fraction'] = d[diag].isna().mean(axis=1)
    embeddings = [c for c in features if c.startswith('cnn_embedding_')]
    d['cnn_embedding_l2'] = np.linalg.norm(d[embeddings].to_numpy(float), axis=1)
    # Contrasts are descriptive derived quantities, never new model inputs.
    contrasts = []
    for role in ['p_half', 'p', '2p']:
        # Exact saved diagnostic window rule from evaluate_period; not a refit.
        period = d[role+'_period_days']
        duration = d[role+'_duration_days']
        col = 'derived__'+role+'_measurement_window_to_duration'
        d[col] = 2*(1.6*duration/period).clip(.015,.08)*period/duration
        contrasts.append(col)
    for role in ['p_half', '2p']:
        for suffix in ['primary_depth_snr', 'secondary_depth_snr', 'odd_even_depth_ratio',
                       'event_stack_coherence_score', 'event_support_count', 'duration_days']:
            col = f'contrast__{role}_minus_p__{suffix}'
            d[col] = d[f'{role}_{suffix}'] - d[f'p_{suffix}']
            contrasts.append(col)
    for model in ['diagnostics_only', 'cnn_representation_only']:
        correct_full = d.full__predicted_class.eq(d.model_physical_target)
        correct_other = d[model+'__predicted_class'].eq(d.model_physical_target)
        d['comparison__'+model] = np.select([
            correct_full & ~correct_other, ~correct_full & correct_other, correct_full & correct_other,
            ~correct_full & ~correct_other & d.full__predicted_class.eq(d[model+'__predicted_class'])],
            ['fixed_by_full', 'introduced_by_full', 'both_correct', 'both_wrong_same_class'],
            default='both_wrong_different_class')
    status = pd.concat([filtered_csv('docs/phase2/phase2_'+cohort+'_generation_status.csv', ids)
                        for cohort in ['local949', 'remaining858']], ignore_index=True)
    assert set(status.epic_id) == ids and not status.epic_id.duplicated().any()
    status_cols = ['epic_id','period_search_status','nominal_diagnostic_status','p_half_p_2p_diagnostic_status','failure_reason']
    d = d.merge(status[status_cols], on='epic_id', validate='one_to_one')
    save(d, 'validation_host_comparisons.csv')
    compact_cols = ['epic_id','group_id','model_physical_target','cohort']
    compact_cols += [c for c in d if '__predicted_class' in c or '__probability__' in c or c.startswith('comparison__')]
    save(d[compact_cols], 'host_prediction_comparison.csv')
    save(d[d.cohort.isin(['EB_to_candidate','candidate_to_EB'])], 'candidate_eb_errors.csv')
    save(d[d.model_physical_target.eq(N) | d.full__predicted_class.eq(N)], 'noise_accounting.csv')
    count_rows = []
    for model, p in predictions.items():
        for true in CLASSES:
            for predicted in CLASSES:
                g = p[p.model_physical_target.eq(true) & p.predicted_class.eq(predicted)]
                count_rows.append(dict(model=model, true_class=true, predicted_class=predicted,
                                       hosts=len(g), groups=g.group_id.nunique()))
    save(pd.DataFrame(count_rows), 'confusion_counts.csv')
    save(d.groupby(['cohort','comparison__diagnostics_only','comparison__cnn_representation_only'], observed=True).size().rename('n').reset_index(), 'joint_model_comparisons.csv')
    summaries = []
    measurements = [c for c in features if not c.startswith('missing__')] + ['diagnostic_missing_fraction', 'cnn_embedding_l2'] + contrasts
    for cohort, g in d.groupby('cohort'):
        for col in measurements:
            x = numeric(g[col]).dropna()
            summaries.append(dict(cohort=cohort, feature=col, hosts=len(g), groups=g.group_id.nunique(),
                                  available=len(x), missing=len(g)-len(x),
                                  minimum=x.min(), q25=x.quantile(.25), median=x.median(), q75=x.quantile(.75), maximum=x.max()))
    summary = pd.DataFrame(summaries)
    save(summary, 'feature_distributions.csv')
    effects = []
    for error, control in [('EB_to_candidate','EB_to_EB'),('candidate_to_EB','candidate_to_candidate')]:
        a, b = d[d.cohort.eq(error)], d[d.cohort.eq(control)]
        for col in measurements:
            x, y = numeric(a[col]).dropna(), numeric(b[col]).dropna()
            effects.append(dict(error_cohort=error, control_cohort=control, feature=col,
                                error_n=len(x), control_n=len(y), error_median=x.median(), control_median=y.median(),
                                median_difference=x.median()-y.median(), cliffs_delta=delta(x,y),
                                error_missing_fraction=1-len(x)/len(a), control_missing_fraction=1-len(y)/len(b)))
    save(pd.DataFrame(effects), 'error_control_effects.csv')
    reasons = []
    for cohort, g in d.groupby('cohort'):
        for col in ['period_confirmation_reason','period_search_status','nominal_diagnostic_status','p_half_p_2p_diagnostic_status','failure_reason']:
            for reason, count in g[col].fillna('').value_counts(dropna=False).items():
                reasons.append(dict(cohort=cohort, field=col, value=reason or '(empty)', n=count, denominator=len(g)))
    save(pd.DataFrame(reasons), 'diagnostic_status_reasons.csv')
    availability = []
    for cohort, g in d.groupby('cohort'):
        availability.append(dict(cohort=cohort,n=len(g),groups=g.group_id.nunique(),
            period_available=int(g.period_available.sum()), ambiguous=int(g.period_ambiguity_flag.eq(1).sum()),
            primary_snr_below_3=int(g.p_primary_depth_snr.lt(3).sum()),
            support_below_2=int(g.p_event_support_count.lt(2).sum()),
            secondary_snr_at_least_3=int(g.p_secondary_depth_snr.ge(3).sum()),
            odd_even_ratio_below_08=int(g.p_odd_even_depth_ratio.lt(.8).sum()),
            odd_even_available=int(g.p_odd_even_depth_ratio.notna().sum())))
    save(pd.DataFrame(availability), 'evidence_availability.csv')
    # Paired group-cluster bootstrap. Draw groups once per replicate, retaining all hosts.
    rng = np.random.default_rng(SEED)
    boots = []
    for true in CLASSES:
        g = d[d.model_physical_target.eq(true)]
        for other in ['diagnostics_only','cnn_representation_only']:
            full_ok = g.full__predicted_class.eq(true).astype(int)
            other_ok = g[other+'__predicted_class'].eq(true).astype(int)
            tab = pd.DataFrame({'group_id':g.group_id, 'difference':full_ok-other_ok, 'n':1}).groupby('group_id').sum()
            draws = rng.integers(0,len(tab),size=(5000,len(tab)))
            ratios = tab.difference.to_numpy()[draws].sum(axis=1)/tab.n.to_numpy()[draws].sum(axis=1)
            boots.append(dict(true_class=true, comparison='full_minus_'+other, n=len(g), groups=len(tab),
                              fixed=int(((full_ok==1)&(other_ok==0)).sum()), introduced=int(((full_ok==0)&(other_ok==1)).sum()),
                              recall_difference=float((full_ok-other_ok).mean()), ci025=float(np.quantile(ratios,.025)), ci975=float(np.quantile(ratios,.975))))
    save(pd.DataFrame(boots), 'paired_group_bootstrap.csv')
    # Audit context is saved separately and is never merged back into scientific d.
    audit = filtered_parquet('data/phase2/phase2_expanded_label_table.parquet', ids)
    audit = audit.merge(d[['epic_id','group_id','cohort']],on='epic_id',validate='one_to_one')
    save(audit, 'audit_context/validation_label_provenance.csv')
    catalogue = filtered_parquet('data/phase2/phase2_expanded_catalogue_evidence.parquet', ids)
    save(catalogue, 'audit_context/validation_catalogue_evidence.csv')
    acquisition_cols = ['epic_id','campaign','input_light_curve_path','tensor_action','tensor_status','embedding_provenance','event_measurement_provenance','cnn_aggregation_provenance']
    acquisition = status[acquisition_cols].merge(d[['epic_id','cohort']],on='epic_id',validate='one_to_one')
    save(acquisition, 'audit_context/validation_acquisition.csv')
    audit_counts=[]
    for frame, cols in [(audit,['campaigns_json','catalogue_present','internal_present','cross_class_conflict','catalogue_multi_planet_or_object_system','internal_archive_class_conflict','internal_normalized_class','archive_normalized_class']),
                        (acquisition,['campaign','tensor_action','event_measurement_provenance'])]:
        for col in cols:
            for (cohort,value), g in frame.groupby(['cohort',col],dropna=False):
                audit_counts.append(dict(cohort=cohort,field=col,value=value,n=len(g)))
    save(pd.DataFrame(audit_counts), 'audit_context/cohort_audit_counts.csv')
    review = select_review(d)
    review = plot_review(review, status)
    assert len(review) == 12 and review.group_id.nunique() == 12
    assert review.plot_status.eq('plotted').all(), 'A selected review host could not be plotted'
    save(review, 'review_selection.csv')
    make_overview(d)
    make_review_index(review, d)
    make_contact_sheet(review)
    manifest = dict(seed=SEED, primary_evidence='saved validation predictions',validation_hosts=len(d),validation_groups=d.group_id.nunique(),
                    prior_exposure='Analysis motivated by already-reported final-test weakness; exploratory post-test-informed validation analysis, not an independent confirmation.',
                    test_access='No test predictions, metrics, or individual test hosts read/inspected. Test directory never opened.',
                    constraints='No model loaded, no training or prediction, no threshold tuning, no period/event regeneration, no integrity audit rerun.',
                    reads=READS,
                    saved_validation_prediction_sha256={k:hashlib.sha256((BASE/(k+'_catboost')/'validation_predictions.csv').read_bytes()).hexdigest() for k in predictions})
    (OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Self-contained deliverables; the reproduction script remains in scripts/.
    with zipfile.ZipFile(OUT/'analysis_bundle.zip','w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and path.suffix != '.zip':
                bundle.write(path,path.relative_to(OUT))
        bundle.write(Path(__file__), 'reproduction/analyze_phase2_candidate_eb_v1.py')
    print(pd.DataFrame(availability).to_string(index=False))
    print(pd.DataFrame(boots).to_string(index=False))
    print(review[['epic_id','cohort','selection_reason','plot_status']].to_string(index=False))


def select_review(d):
    result=[]
    for cohort in ['EB_to_candidate','candidate_to_EB','EB_to_EB','candidate_to_candidate']:
        g=d[d.cohort.eq(cohort)].copy()
        g['selection_hash']=g.epic_id.map(lambda x: hashlib.sha256(f'{SEED}|{x}'.encode()).hexdigest())
        g=g.sort_values('selection_hash')
        strata=[('missing_scientific_period',~g.period_available),
                ('secondary_snr_ge_3',g.p_secondary_depth_snr.ge(3)),
                ('weak_primary_or_support',g.p_primary_depth_snr.lt(3)|g.p_event_support_count.lt(2)),
                ('hash_fill',pd.Series(True,index=g.index))]
        selected=[]
        used_groups=set()
        for name, mask in strata:
            eligible=g[mask & ~g.group_id.isin(used_groups)]
            take=3-len(selected) if name=='hash_fill' else min(1,3-len(selected))
            for _,row in eligible.iterrows():
                if take<=0: break
                if row.group_id in used_groups: continue
                row=row.copy(); row['selection_reason']=name
                selected.append(row); used_groups.add(row.group_id); take-=1
        result.extend(selected)
    return pd.DataFrame(result).reset_index(drop=True)


def load_plot_lc(paths):
    times=[]; residuals=[]; raw=[]; used=[]
    for path in paths:
        path=Path(path)
        if not path.is_absolute(): path=ROOT/path
        record(path,'selected validation review host light curve only; plotting normalization')
        with fits.open(path,memmap=False) as hdul:
            table=hdul[1].data
            names=set(table.names)
            flux_col=next(c for c in ['FLUX','PDCSAP_FLUX','SAP_FLUX'] if c in names)
            qcol=next((c for c in ['QUALITY','SAP_QUALITY'] if c in names),None)
            t=np.asarray(table['TIME'],dtype=np.float64).reshape(-1)
            y=np.asarray(table[flux_col],dtype=np.float32).reshape(-1)
            q=np.asarray(table[qcol]).reshape(-1) if qcol else np.zeros(len(t))
        finite=np.isfinite(t)&np.isfinite(y)
        keep=finite&(q==0)
        fallback=keep.sum()<512
        if fallback: keep=finite
        t,y=t[keep],y[keep]
        if len(t)<512: raise ValueError('fewer than 512 finite cadences')
        if np.median(np.diff(np.sort(t)))<.01:
            bins=np.floor((t-t.min())/(29.4244/(24*60))).astype(int)
            b=pd.DataFrame({'bin':bins,'t':t,'y':y}).groupby('bin',sort=True).median()
            t,y=b.t.to_numpy(np.float64),b.y.to_numpy(np.float32)
        r=np.asarray(K2SNR().normalize(time=t,flux=y)['resid'],float)
        ok=np.isfinite(t)&np.isfinite(r)
        times.append(t[ok]); residuals.append(r[ok]); raw.append((y/np.median(y)-1)[ok])
        used.append(dict(path=str(path),flux_column=flux_col,quality_fallback=bool(fallback),cadences=int(ok.sum())))
    return np.concatenate(times),np.concatenate(residuals),np.concatenate(raw),used


def plot_review(review,status):
    statuses=status.set_index('epic_id')
    plot_sources=[]
    for i,row in review.iterrows():
        fig,axes=plt.subplots(3,3,figsize=(15,11),layout='constrained')
        try:
            paths=json.loads(statuses.loc[row.epic_id,'input_light_curve_path'])
            t,r,raw,used=load_plot_lc(paths)
            plot_sources.append(dict(epic_id=row.epic_id,inputs=used))
            for j,(role,factor,label) in enumerate([('p_half',.5,'P/2'),('p',1,'P'),('2p',2,'2P')]):
                period=float(row.validation_period_days)*factor
                if not row.period_available:
                    for ax in axes[:,j]:
                        ax.text(.5,.5,'Scientific period unavailable\nNo catalogue substitution',ha='center',va='center',transform=ax.transAxes)
                    continue
                center=row[role+'_cluster_center_phase']
                centered=np.isfinite(center)
                if not centered: center=0
                phase=(t/period-center+.5)%1-.5
                for ax,y,title in [(axes[0,j],raw,'Normalized input flux'),(axes[1,j],r,'Existing pipeline detrending')]:
                    ax.scatter(phase,y,s=2,alpha=.17,color='#506679',rasterized=True)
                    bins=np.linspace(-.5,.5,121)
                    idx=np.digitize(phase,bins)-1
                    med=np.array([np.median(y[idx==b]) if np.sum(idx==b)>=3 else np.nan for b in range(120)])
                    ax.plot((bins[1:]+bins[:-1])/2,med,color='#d04b36',lw=1.3)
                    ax.axvline(0,color='k',lw=.5,alpha=.4)
                    ax.set_xlim(-.5,.5)
                    ax.set_title(f'{label} = {period:.5g} d | {title}',fontsize=10)
                    ax.set_xlabel('Phase from saved event center' if centered else 'Phase (zero reference; center absent)')
                    ax.set_ylabel('Relative flux')
                    ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
                annotation='Primary SNR {:.2g}; secondary SNR {:.2g}\nodd/even {:.2g}; support {}; coherence {:.2g}'.format(
                    row[role+'_primary_depth_snr'],row[role+'_secondary_depth_snr'],row[role+'_odd_even_depth_ratio'],
                    row[role+'_event_support_count'],row[role+'_event_stack_coherence_score'])
                axes[1,j].text(.02,.98,annotation,ha='left',va='top',fontsize=8,transform=axes[1,j].transAxes,
                               bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
                ax=axes[2,j]
                duration=row[role+'_duration_days']
                width=min(.2,max(.025,3*duration/period)) if np.isfinite(duration) else .1
                keep=np.abs(phase)<=width
                ax.scatter(phase[keep],r[keep],s=4,alpha=.35,color='#506679',rasterized=True)
                bins=np.linspace(-width,width,61)
                idx=np.digitize(phase,bins)-1
                med=np.array([np.median(r[idx==b]) if np.sum(idx==b)>=3 else np.nan for b in range(60)])
                ax.plot((bins[1:]+bins[:-1])/2,med,color='#d04b36',lw=1.3)
                lo,hi=np.quantile(r,[.005,.995]); pad=max((hi-lo)*.1,1e-7)
                ax.set_ylim(lo-pad,hi+pad); ax.set_xlim(-width,width)
                omitted=int((keep&((r<lo-pad)|(r>hi+pad))).sum())
                ax.set_title(f'{label}: event zoom; {omitted} points outside y view',fontsize=10)
                ax.set_xlabel('Phase from saved center; y view = 0.5–99.5% + margin')
                ax.set_ylabel('Detrended relative flux')
                ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
            review.loc[i,'plot_status']='plotted'
            review.loc[i,'plot_cadences']=len(t)
        except (OSError,ValueError,KeyError,StopIteration) as exc:
            review.loc[i,'plot_status']=f'unavailable: {exc}'
            for ax in axes.flat: ax.text(.5,.5,str(exc),ha='center',va='center',wrap=True,transform=ax.transAxes)
        title=f'{row.epic_id} | {row.cohort} | {row.selection_reason}\n'
        title+=f'Full: {SHORT[row.full__predicted_class]} | diagnostics: {SHORT[row.diagnostics_only__predicted_class]} | CNN representation: {SHORT[row.cnn_representation_only__predicted_class]} | frozen CNN score: {row.cnn_probability:.3f}'
        fig.suptitle(title,fontsize=12)
        fig.savefig(OUT/'review_plots'/f'{row.epic_id}.png',dpi=140)
        plt.close(fig)
        review.loc[i,'plot_file']='review_plots/'+row.epic_id+'.png'
    (OUT/'audit_context/review_light_curve_sources.json').write_text(json.dumps(plot_sources,indent=2)+'\n')
    return review


def make_overview(d):
    cohorts=['EB_to_candidate','EB_to_EB','candidate_to_EB','candidate_to_candidate']
    fields=['cnn_probability','p_primary_depth_snr','p_secondary_depth_snr','p_odd_even_depth_ratio','p_event_stack_coherence_score','diagnostic_missing_fraction']
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ax,col in zip(axes.flat,fields):
        vals=[numeric(d.loc[d.cohort.eq(c),col]).dropna().to_numpy() for c in cohorts]
        ax.boxplot(vals,showfliers=True, tick_labels=[c.replace('_to_',' → ')+'\nn='+str(len(v)) for c,v in zip(cohorts,vals)])
        ax.set_title(col,fontsize=10)
        ax.tick_params(axis='x',labelsize=8)
        if col.endswith('snr') or col.endswith('ratio'): ax.set_yscale('symlog',linthresh=1)
    fig.suptitle('Saved validation diagnostics: both confusion directions and same-class controls\n'
                 f'{int(d.period_available.sum())}/{len(d)} have a positive scientific period; missing-period cases = {int((~d.period_available).sum())}.',fontsize=12)
    fig.savefig(OUT/'validation_distributions.png',dpi=140)
    plt.close(fig)


def make_review_index(review, d):
    header='''<!doctype html><html lang="en"><meta charset="utf-8"><title>AstroSeq validation review</title>
    <style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:0 24px;color:#172633}
    img{width:100%;height:auto}article{margin:40px 0;border-top:2px solid #d9e0e6}a{color:#175e97}
    .note{background:#eef4f8;padding:20px;line-height:1.6}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style>
    <h1>AstroSeq Phase 2 baseline v1: validation review</h1>
    <p class="note">Exploratory analysis motivated by prior exposure to the reported final-test weakness.
    Only saved validation predictions and validation-host evidence are used here. No models or labels changed.</p>
    <p><a href="REPORT.md">Concise report</a> · <a href="review_selection.csv">Selection and saved diagnostics</a> ·
    <a href="validation_host_comparisons.csv">All validation hosts</a> · <a href="audit_context/README.md">Separate audit context</a></p>'''
    missing=int((~d.period_available).sum())
    body=[header, f'<p class="note">Missing scientific period: {missing}/{len(d)} validation hosts. '
          'No catalogue periods are substituted. Every selected host is folded at scientific P/2, P and 2P.</p>',
          '<p>Three distinct groups per cohort. Within each cohort select the lowest SHA256(seed|epic_id), seed=20260908, '
          'first from missing-period cases, then saved P secondary SNR ≥3, then primary SNR &lt;3 or support &lt;2; '
          'fill remaining places by hash, up to three. Skip already selected groups. These are review strata, not classifier thresholds.</p>',
          '<p>Top: normalized input; middle: K2SNR detrending using the existing pipeline; bottom: event zoom. '
          'Gray points are cadences; red points/lines are medians (at least three cadences per bin). '
          '120 phase bins in full views, 60 in zooms. Full views show all points; zoom y clipping is counted. '
          'Each fold uses its saved event center; offsets are not visually corrected. Sparse bin medians may look jagged. '
          'Saved SNR means depth divided by out-of-event scatter, not fitted detection significance.</p>',
          '<img src="validation_distributions.png" alt="Validation diagnostic distributions">']
    for _,r in review.iterrows():
        body.append(f'<article><h2>{html.escape(r.epic_id)} — {html.escape(r.cohort)}</h2>'
                    f'<p>Selection: {html.escape(r.selection_reason)}. Plot status: {html.escape(r.plot_status)}. '
                    f'Period ambiguity: {bool(r.period_ambiguity_flag)}.</p>'
                    f'<a href="{r.plot_file}"><img loading="lazy" src="{r.plot_file}" alt="P/2, P and 2P folds for {r.epic_id}"></a></article>')
    (OUT/'review.html').write_text('\n'.join(body)+'</html>',encoding='utf-8')


def make_contact_sheet(review):
    sheet=Image.new('RGB',(1800,1840),'white')
    draw=ImageDraw.Draw(sheet)
    for i, row in review.iterrows():
        with Image.open(OUT/row.plot_file) as im:
            thumb=ImageOps.contain(im,(600,440))
            sheet.paste(thumb,((i%3)*600,(i//3)*460+20))
        draw.text(((i%3)*600+10,(i//3)*460+3),row.epic_id+' '+row.cohort,fill='black')
    sheet.save(OUT/'review_contact_sheet.png')


if __name__=='__main__':
    main()
