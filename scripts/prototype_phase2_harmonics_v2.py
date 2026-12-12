"""Generate a bounded, label-blind TRAINING-ONLY prototype, never classifiers.

Run from repository root; writes only experiments/phase2/harmonic_measurements_v2_0_0_training.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import platform
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.Classifiers.K2.ExperimentalV2.harmonic_measurements import (
    Config,measure_harmonic,block_partition,circular_delta,stable_int)
from src.Classifiers.K2.Systematics.K2_SNR import K2SNR

OUT=ROOT/'experiments/phase2/harmonic_measurements_v2_0_0_training'
CFG=Config()
ROLES=[('p_half',.5),('p',1.),('2p',2.)]
SOURCE_FIELDS=['period_days','cluster_center_phase','duration_days','primary_depth','secondary_depth',
               'secondary_depth_snr','odd_even_depth_ratio','event_family_count']
INPUTS=[]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')


def training_assignments():
    path=ROOT/'docs/phase2/split_freeze_v1/split_manifest.csv'
    # Stream and immediately discard non-training records; never retain their IDs/labels.
    with path.open(newline='',encoding='utf-8-sig') as f:
        rows=[{'epic_id':r['epic_id'],'group_id':r['group_id']} for r in csv.DictReader(f) if r['partition']=='train']
    return pd.DataFrame(rows)


def select_training():
    assignments=training_assignments()
    columns=['epic_id','validation_period_days']+[role+'_'+field for role,_ in ROLES for field in SOURCE_FIELDS]
    path=ROOT/'data/phase2/phase2_full1798_feature_table.parquet'
    d=pd.read_parquet(path,columns=columns,filters=[('epic_id','in',assignments.epic_id.tolist())])
    d=assignments.merge(d,on='epic_id',validate='one_to_one')
    assert len(d)==len(assignments)
    # Read only the explicit feature policy; no selection based on labels or provenance.
    policy=json.loads((ROOT/'docs/phase2/split_freeze_v1/feature_policy.json').read_text())
    assert set(columns)-{'epic_id'} <= set(policy['primary_allowlist'])
    d['selection_key']=d.group_id.map(lambda g:hashlib.sha256(f'{CFG.seed}|selection|{g}'.encode()).hexdigest())
    d=d.sort_values(['selection_key','epic_id'])
    ratio=2*(1.6*d.p_duration_days/d.validation_period_days).clip(.015,.08)*d.validation_period_days/d.p_duration_days
    strata=[('narrow_old_window',ratio.gt(5)),
            ('phase_boundary',np.minimum(d.p_cluster_center_phase,1-d.p_cluster_center_phase)<.05),
            ('poor_parity',d.p_odd_even_depth_ratio.isna()|d.p_event_family_count.lt(4)),
            ('apparent_2p_secondary',d['2p_secondary_depth_snr'].ge(3)),
            ('shared_signal',d.group_id.duplicated(keep=False)),('hash_fill',pd.Series(True,index=d.index))]
    groups={}
    for name,mask in strata:
        target=48-len(groups) if name=='hash_fill' else (2 if name=='shared_signal' else 8)
        for group in d.loc[mask,'group_id'].drop_duplicates():
            if target<=0:break
            if group not in groups:groups[group]=name;target-=1
    selected=d[d.group_id.isin(groups)].copy()
    selected['selection_stratum']=selected.group_id.map(groups)
    selected=selected.sort_values(['selection_key','epic_id'])
    paths={}
    for cohort in ['local949','remaining858']:
        path=ROOT/f'docs/phase2/phase2_{cohort}_generation_status.csv'
        with path.open(newline='',encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['epic_id'] in set(selected.epic_id): paths[r['epic_id']]=json.loads(r['input_light_curve_path'])
    assert set(paths)==set(selected.epic_id)
    return selected,paths,dict(training_hosts=len(d),training_groups=int(d.group_id.nunique()),selection_groups=len(groups))


def load_training_lc(paths,group_id):
    ts=[];ys=[];records=[]
    for value in sorted(set(paths)):
        path=Path(value)
        if not path.is_absolute():path=ROOT/path
        with fits.open(path,memmap=False) as hdul:
            data=hdul[1].data;names=set(data.names)
            fc=next(c for c in ['FLUX','PDCSAP_FLUX','SAP_FLUX'] if c in names)
            qc=next((c for c in ['QUALITY','SAP_QUALITY'] if c in names),None)
            t=np.array(data['TIME'],float).reshape(-1);f=np.array(data[fc],float).reshape(-1)
            q=np.array(data[qc]).reshape(-1) if qc else np.zeros(len(t))
        keep=np.isfinite(t)&np.isfinite(f)&(q==0);raw_n=len(t);t,f=t[keep],f[keep]
        order=np.lexsort((f,t));t,f=t[order],f[order]
        if len(t)<20:raise ValueError('insufficient_quality_zero_cadences')
        # Short cadence: deterministic fixed-origin long-cadence bins, within block/source.
        if np.median(np.diff(t)[np.diff(t)>0])<.01:
            bins=np.floor(t/(29.4244/(24*60))).astype(int)
            # Never mix raw fit/held cadences in a bin straddling a block edge.
            raw_blocks=np.floor(t/CFG.block_days).astype(np.int64)
            b=pd.DataFrame({'block':raw_blocks,'bin':bins,'t':t,'f':f}).groupby(['block','bin'],sort=True).median()
            t,f=b.t.to_numpy(),b.f.to_numpy()
        blocks,_,_=block_partition(t,group_id,CFG)
        kept=0
        for block in np.unique(blocks):
            bt,bf=t[blocks==block],f[blocks==block]
            cuts=np.r_[0,np.flatnonzero(np.diff(bt)>.5)+1,len(bt)]
            for a,b in zip(cuts[:-1],cuts[1:]):
                if b-a<20:continue
                residual=K2SNR().normalize(time=bt[a:b],flux=bf[a:b])['resid']
                ts.append(bt[a:b]);ys.append(residual);kept+=b-a
        records.append(dict(path=str(path),sha256=sha(path),flux_column=fc,quality_column=qc,
                            input_cadences=raw_n,quality_zero_cadences=int(keep.sum()),preprocessed_cadences=int(kept)))
    if not ts:raise ValueError('no_supported_preprocessing_block')
    # One cadence at a timestamp regardless of overlapping product copies.
    frame=pd.DataFrame({'time':np.concatenate(ts),'flux':np.concatenate(ys)}).groupby('time',sort=True).flux.median()
    return frame.index.to_numpy(),frame.to_numpy(),records


def broad_depth(t,y,period,center,duration):
    if not all(np.isfinite([period,center,duration])) or period<=0:return np.nan
    half=float(np.clip(1.6*duration/period,.015,.08))
    phase=circular_delta(t/period,center)
    inside=np.abs(phase)<=half;outside=np.abs(phase)>=min(.45,half*3)
    return float(np.median(y[outside])-np.median(y[inside])) if inside.any() and outside.any() else np.nan


def plot_host(host,rows,t,y):
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    _,held,_=block_partition(t,host.group_id,CFG)
    for j,row in enumerate(rows):
        period=row['period_days'];center=row.get('primary_center_phase',0)
        for split,mask,color in [('fit',~held,'#607383'),('held',held,'#138b9c')]:
            phase=circular_delta(t/period,center)
            axes[0,j].scatter(phase[mask],y[mask],s=2,alpha=.25,color=color,label=split)
            axes[1,j].scatter(phase[mask]*period,y[mask],s=4,alpha=.4,color=color)
        w=row.get('primary_width_days',.08)
        for ax in axes[:,j]:ax.axvline(0,color='black',lw=.8)
        axes[0,j].axvspan(-w/(2*period),w/(2*period),color='orange',alpha=.3,label='v2 primary width')
        oldcenter=row['old_center_phase'];oldwidth=row['old_window_days']
        oldoffset=float(circular_delta(oldcenter,center))
        for offset in [oldoffset-1,oldoffset,oldoffset+1]:
            axes[0,j].axvspan(offset-oldwidth/(2*period),offset+oldwidth/(2*period),color='red',alpha=.1)
        axes[0,j].set_xlim(-.5,.5)
        axes[1,j].axvspan(-w/2,w/2,color='orange',alpha=.3)
        axes[1,j].set_xlim(-max(3*w,.1),max(3*w,.1))
        lo,hi=np.quantile(y,[.002,.998]);margin=max((hi-lo)*.1,1e-6)
        axes[1,j].set_ylim(lo-margin,hi+margin)
        axes[0,j].set_title(f"{row['period_role']} = {period:.5g} d\n{row.get('secondary_status','input failure')}",fontsize=9)
        axes[1,j].set_title(f"width {w:.4g} d; fallback {row.get('primary_fallback_used',True)}",fontsize=9)
        axes[0,j].set_xlabel('Phase from fitted/fallback primary; red = old window')
        axes[1,j].set_xlabel('Days from primary; y limited to 0.2–99.8% + margin')
        for ax in axes[:,j]:ax.set_ylabel('Block-detrended relative flux')
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'TRAINING ONLY · {host.epic_id} · {host.selection_stratum}',fontsize=12)
    fig.savefig(OUT/'examples'/f'{host.epic_id}.png',dpi=130);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite-experimental',action='store_true')
    args=parser.parse_args()
    if OUT.exists() and not args.overwrite_experimental:raise FileExistsError('Prototype output exists; use --overwrite-experimental for this v2 directory only')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'examples').mkdir(exist_ok=True)
    selected,paths,population=select_training()
    selected.to_csv(OUT/'training_input_diagnostics.csv',index=False)
    config=asdict(CFG)
    config.update(status='proposed_not_frozen',selection='48 training groups; all selected group members; hash strata 8/8/8/8/2 then fill',
                  preprocessing='quality zero only; per-source per-group-time-block K2SNR; split gaps >0.5 d; >=20 cadences; duplicate-time median',
                  periods='existing label-blind scientific P multiplied by 0.5,1,2; never optimized',
                  access='training-only; no class labels, catalogue data, validation outcomes, test artifacts or models')
    dump(OUT/'proposed_configuration.json',config)
    all_rows=[];all_epochs=[];source_records=[]
    # Focus examples are fixed by input diagnostic strata, never chosen by outcomes.
    example_ids=set(selected.groupby('selection_stratum',sort=True).head(2).epic_id)
    for i,host in selected.reset_index(drop=True).iterrows():
        try:
            t,y,records=load_training_lc(paths[host.epic_id],host.group_id)
            source_records.append(dict(epic_id=host.epic_id,group_id=host.group_id,inputs=records))
            rows=[]
            for role,factor in ROLES:
                p=float(host.validation_period_days)*factor
                r,ep=measure_harmonic(t,y,p,host.group_id,old_center=host[role+'_cluster_center_phase'],cfg=CFG)
                r.update(epic_id=host.epic_id,group_id=host.group_id,period_role=role,selection_stratum=host.selection_stratum)
                r.update(old_center_phase=host[role+'_cluster_center_phase'],old_duration_days=host[role+'_duration_days'],
                         old_primary_depth=host[role+'_primary_depth'],old_secondary_depth=host[role+'_secondary_depth'],
                         old_secondary_snr=host[role+'_secondary_depth_snr'],old_odd_even_ratio=host[role+'_odd_even_depth_ratio'])
                r['old_window_days']=2*np.clip(1.6*r['old_duration_days']/p,.015,.08)*p
                _,held,_=block_partition(t,host.group_id,CFG)
                for name,mask in [('fit',~held),('held',held)]:
                    r['old_on_v2_'+name+'_depth']=broad_depth(t[mask],y[mask],p,r['old_center_phase'],r['old_duration_days'])
                r['width_to_old_window']=r.get('primary_width_days',np.nan)/r['old_window_days']
                r['width_to_old_duration']=r.get('primary_width_days',np.nan)/r['old_duration_days']
                r['held_depth_minus_old_on_v2']=r.get('held_primary_depth',np.nan)-r['old_on_v2_held_depth']
                rows.append(r)
                if len(ep):
                    ep['epic_id']=host.epic_id;ep['group_id']=host.group_id;ep['period_role']=role
                    all_epochs.append(ep)
            all_rows.extend(rows)
            if host.epic_id in example_ids:plot_host(host,rows,t,y)
        except (OSError,ValueError,KeyError,StopIteration) as exc:
            for role,factor in ROLES:
                all_rows.append(dict(epic_id=host.epic_id,group_id=host.group_id,period_role=role,
                                     period_days=float(host.validation_period_days)*factor,measurement_version=CFG.version,
                                     selection_stratum=host.selection_stratum,status='input_failure',failure_reason=str(exc)))
        if (i+1)%4==0:print(f'training hosts processed={i+1}/{len(selected)}',flush=True)
    measurements=pd.DataFrame(all_rows)
    # Complete per-row missingness, including failure rows and comparison-only fields.
    measurements['missingness_json']=measurements.apply(lambda r:json.dumps({c:'see failure_reason, fallback_reason or split/component reason'
        for c in measurements if c!='missingness_json' and pd.isna(r[c])},sort_keys=True),axis=1)
    measurements.to_csv(OUT/'training_measurements.csv',index=False)
    measurements.to_parquet(OUT/'training_measurements.parquet',index=False)
    epochs=pd.concat(all_epochs,ignore_index=True) if all_epochs else pd.DataFrame()
    epochs.to_parquet(OUT/'training_epochs.parquet',index=False)
    dump(OUT/'training_source_manifest.json',dict(population=population,selected_hosts=len(selected),inputs=source_records))
    from scripts.report_phase2_harmonics_v2 import write_reports
    write_reports(OUT,measurements,epochs,selected,config)
    source_paths=[Path(__file__),ROOT/'scripts/report_phase2_harmonics_v2.py',
                  ROOT/'src/Classifiers/K2/ExperimentalV2/harmonic_measurements.py',
                  ROOT/'src/Classifiers/K2/Systematics/K2_SNR.py',ROOT/'scripts/prepare_gatevetter_v0_2_deep_review.py',
                  ROOT/'tests/test_phase2_harmonic_measurements_v2.py',
                  ROOT/'docs/phase2/split_freeze_v1/split_manifest.csv',ROOT/'docs/phase2/split_freeze_v1/feature_policy.json']
    outputs=[p for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_hashes.json']
    dump(OUT/'artifact_hashes.json',dict(source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source_paths},
                                       artifact_sha256={str(p.relative_to(OUT)):sha(p) for p in sorted(outputs)},
                                       python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__))
    print(f'Completed {len(measurements)} training harmonic rows; {len(epochs)} event epoch rows.',flush=True)


if __name__=='__main__':main()
