"""Experimental label-blind harmonic measurements, version 2.0.0.

No catalogue/target/provenance input, period search, model, or filesystem access.
All phases refer to absolute input time zero. Fit geometry never reads held flux.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import numpy as np
import pandas as pd

VERSION = '2.0.0-experimental'
EPOCH_COLUMNS = ['epoch','epoch_time_days','block_id','split','parity','occupied_cadences',
                 'left_cadences','right_cadences','coverage','left_coverage','right_coverage',
                 'depth','usable','failure_reason']


@dataclass(frozen=True)
class Config:
    version: str = VERSION
    seed: int = 20260909
    block_days: float = 8.0
    guard_days: float = 0.8
    held_modulus: int = 3
    phase_bins: int = 4096
    widths_days: tuple = (0.040868, 0.061302, 0.081736, 0.122604, 0.163472, 0.245208, 0.326944, 0.4)
    max_width_fraction: float = 0.15
    fallback_width_days: float = 0.081736
    top_centres_per_width: int = 6
    min_fit_epochs: int = 2
    min_event_cadences: int = 2
    min_side_cadences: int = 3
    min_coverage: float = 0.5
    min_uncertainty_blocks: int = 3
    bootstrap_replicates: int = 256
    half_phase_tolerance: float = 0.03
    equivalent_depth_fraction: float = 0.2
    fit_round_digits: int = 12
    crossfit_repeats: int = 4
    min_usable_draws: int = 6
    min_detection_frequency: float = .8
    max_center_dispersion_widths: float = .5
    max_width_relative_dispersion: float = .5
    max_grid_edge_frequency: float = .5
    max_identity_switch_frequency: float = .1

    def __post_init__(self):
        if (not self.widths_days or tuple(sorted(set(self.widths_days))) != self.widths_days
                or min(self.widths_days)<=0 or self.guard_days<2*max(self.widths_days)
                or self.block_days<=2*self.guard_days or self.held_modulus<2
                or self.phase_bins<256 or self.bootstrap_replicates<16
                or self.min_uncertainty_blocks<3 or self.crossfit_repeats<2
                or not 1<=self.min_usable_draws<=self.crossfit_repeats*self.held_modulus):
            raise ValueError('invalid_measurement_configuration')


def stable_int(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], 'big')


def block_partition(time, group_id, cfg=Config()):
    block = np.floor(np.asarray(time)/cfg.block_days).astype(np.int64)
    mapping = {b: stable_int(f'{cfg.seed}|{group_id}|partition|{b}') % cfg.held_modulus == 0
               for b in np.unique(block)}
    held = np.array([mapping[b] for b in block])
    local = np.asarray(time)-block*cfg.block_days
    interior = (local >= cfg.guard_days) & (local <= cfg.block_days-cfg.guard_days)
    return block, held, interior


def circular_delta(phase, center):
    return (np.asarray(phase)-center+0.5) % 1-0.5


def epoch_measurements(t, y, period, center, width, group_id, cfg=Config(), other=None):
    """All predicted epochs, including nondetections and explicit coverage failures."""
    if not len(t):
        return pd.DataFrame(columns=EPOCH_COLUMNS)
    blocks, held, _ = block_partition(t, group_id, cfg)
    cadence = np.median(np.diff(t)[np.diff(t)>0]) if np.any(np.diff(t)>0) else np.nan
    first = int(np.ceil(t.min()/period-center))
    last = int(np.floor(t.max()/period-center))
    rows=[]
    for k in range(first,last+1):
        epoch_time=(k+center)*period
        block=int(np.floor(epoch_time/cfg.block_days))
        split='held' if stable_int(f'{cfg.seed}|{group_id}|partition|{block}') % cfg.held_modulus == 0 else 'fit'
        a,b=np.searchsorted(t,[epoch_time-2*width,epoch_time+2*width],side='left')
        tt=t[a:b]; yy=y[a:b]; dt=tt-epoch_time
        allowed=np.isfinite(yy)
        if other is not None:
            other_center,other_width=other
            allowed &= np.abs(circular_delta(tt/period,other_center))*period > other_width/2
        inside=(np.abs(dt)<=width/2)&allowed
        left=(dt>=-2*width)&(dt<=-width)&allowed
        right=(dt>=width)&(dt<=2*width)&allowed
        n,nl,nr=int(inside.sum()),int(left.sum()),int(right.sum())
        coverage=min(1.,n*cadence/width) if np.isfinite(cadence) else 0.
        lc=min(1.,nl*cadence/width) if np.isfinite(cadence) else 0.
        rc=min(1.,nr*cadence/width) if np.isfinite(cadence) else 0.
        reasons=[]
        if epoch_time-2*width < block*cfg.block_days or epoch_time+2*width >= (block+1)*cfg.block_days:
            reasons.append('window_crosses_group_block')
        if n<cfg.min_event_cadences: reasons.append('insufficient_event_cadences')
        if nl<cfg.min_side_cadences or nr<cfg.min_side_cadences: reasons.append('insufficient_sidebands')
        if min(coverage,lc,rc)<cfg.min_coverage: reasons.append('poor_coverage')
        depth=np.nan
        if not reasons:
            # Linear local baseline from separate left/right medians; no global trend fit.
            lt,rt=np.median(dt[left]),np.median(dt[right])
            ly,ry=np.median(yy[left]),np.median(yy[right])
            baseline=ly+(ry-ly)*(dt[inside]-lt)/(rt-lt)
            depth=float(np.median(baseline-yy[inside]))
        rows.append(dict(epoch=k,epoch_time_days=epoch_time,block_id=block,split=split,
                         parity='odd' if k%2 else 'even',occupied_cadences=n,left_cadences=nl,right_cadences=nr,
                         coverage=coverage,left_coverage=lc,right_coverage=rc,depth=depth,
                         usable=not reasons,failure_reason='|'.join(reasons)))
    return pd.DataFrame(rows,columns=EPOCH_COLUMNS)


def fit_candidates(t,y,period,group_id,cfg=Config(),fitting_blocks=None):
    block,held,interior=block_partition(t,group_id,cfg)
    use=(~held if fitting_blocks is None else np.isin(block,fitting_blocks)) & interior & np.isfinite(y)
    tt,yy=t[use],y[use]
    if len(tt)<20: return []
    phases=np.mod(tt/period,1)
    index=np.floor(phases*cfg.phase_bins).astype(int)%cfg.phase_bins
    counts=np.bincount(index,minlength=cfg.phase_bins)
    sums=np.bincount(index,weights=yy,minlength=cfg.phase_bins)
    widths=[w for w in cfg.widths_days if w<=cfg.max_width_fraction*period]
    candidates=[]
    for width in widths:
        half=max(1,int(np.round(width/period*cfg.phase_bins/2)))
        n=sum(np.roll(counts,j) for j in range(-half,half+1))
        s=sum(np.roll(sums,j) for j in range(-half,half+1))
        score=np.where(n>=4,-s/np.sqrt(np.maximum(n,1)),-np.inf)
        for _ in range(cfg.top_centres_per_width):
            # Explicit smaller phase wins exact score ties; smaller width wins later ties.
            i=int(np.argmax(np.round(score,cfg.fit_round_digits)))
            if not np.isfinite(score[i]) or score[i]<=0: break
            center=(i+.5)/cfg.phase_bins
            ep=epoch_measurements(tt,yy,period,center,width,group_id,cfg)
            usable=ep[ep.usable & (ep.split.eq('fit') if fitting_blocks is None else ep.block_id.isin(fitting_blocks))] if len(ep) else ep
            if fitting_blocks is not None and usable.block_id.nunique()<cfg.min_uncertainty_blocks:
                usable=usable.iloc[:0]
            if len(usable)>=cfg.min_fit_epochs:
                depth=float(usable.depth.median())
                if depth>0 and (usable.depth>0).mean()>=.6:
                    candidates.append(dict(center=center,width=width,depth=depth,epochs=len(usable),fit_score=float(score[i])))
            dist=np.abs(circular_delta((np.arange(cfg.phase_bins)+.5)/cfg.phase_bins,center))*period
            score[dist<max(width,period/cfg.phase_bins)]=-np.inf
    # Optimize box score/width for each local event before ordering distinct events by depth.
    unique=[]
    for candidate in sorted(candidates,key=lambda x:(-round(x['fit_score'],cfg.fit_round_digits),x['width'],x['center'])):
        if all(abs(circular_delta(candidate['center'],c['center']))*period > (candidate['width']+c['width'])/2 for c in unique):
            unique.append(candidate)
    return sorted(unique,key=lambda x:(-round(x['depth'],cfg.fit_round_digits),x['width'],x['center']))


def block_weights(blocks,group_id,cfg):
    """Poisson(1) cluster bootstrap; identical group/block/replicate weights everywhere."""
    return np.column_stack([np.random.default_rng(stable_int(f'{cfg.seed}|{group_id}|bootstrap|{b}'))
                            .poisson(1,cfg.bootstrap_replicates) for b in blocks])


def summary(ep,group_id,cfg=Config()):
    good=ep[ep.usable] if len(ep) else ep
    result=dict(depth=np.nan,uncertainty=np.nan,ci_low=np.nan,ci_high=np.nan,n_epochs=len(good),
                n_blocks=0,n_cadences=0,coverage=np.nan,positive_fraction=np.nan,reason='no_usable_epochs')
    if not len(good): return result
    result.update(depth=float(good.depth.median()),n_blocks=int(good.block_id.nunique()),
                  n_cadences=int(good.occupied_cadences.sum()),coverage=float(good.coverage.mean()),
                  positive_fraction=float(good.depth.gt(0).mean()),reason='')
    blocks=np.sort(good.block_id.unique())
    if len(blocks)<cfg.min_uncertainty_blocks:
        result['reason']='fewer_than_three_independent_blocks'
        return result
    weights=block_weights(blocks,group_id,cfg)
    values=[]
    depths=good.depth.to_numpy()
    lookup={b:i for i,b in enumerate(blocks)}
    indices=np.array([lookup[b] for b in good.block_id])
    for w in weights:
        sample=np.repeat(depths,w[indices])
        if len(sample): values.append(np.median(sample))
    if len(values)<cfg.bootstrap_replicates*.8:
        result['reason']='too_few_nonempty_bootstrap_replicates'
        return result
    result.update(uncertainty=float(np.std(values,ddof=1)),ci_low=float(np.quantile(values,.025)),
                  ci_high=float(np.quantile(values,.975)))
    return result


def secondary_status(primary,secondary,phase_separation,width_ratio,fit_supported,cfg=Config()):
    if not fit_supported: return 'unsupported_fit'
    if not np.isfinite(primary['ci_low']) or not np.isfinite(secondary['ci_low']): return 'unresolved_held_uncertainty'
    if primary['ci_low']<=0 or secondary['ci_low']<=0: return 'unsupported_held_depth'
    half=abs(phase_separation-.5)<=cfg.half_phase_tolerance
    relative=abs(primary['depth']-secondary['depth'])/max(abs(primary['depth']),abs(secondary['depth']),1e-15)
    intervals_overlap=primary['ci_low']<=secondary['ci_high'] and secondary['ci_low']<=primary['ci_high']
    if half and (relative<=cfg.equivalent_depth_fraction or intervals_overlap) and 2/3<=width_ratio<=1.5:
        return 'repeated_primary_or_equal_depth_binary_ambiguous'
    if half and intervals_overlap: return 'unresolved_event_identity'
    return 'separate_event_supported_photometrically'


def measure_harmonic(time,flux,period,group_id,old_center=np.nan,cfg=Config()):
    """flux is preprocessed per independent group block; old_center only gives offset."""
    t=np.asarray(time,float); y=np.asarray(flux,float)
    if t.shape!=y.shape: raise ValueError('time_flux_shape_mismatch')
    good=np.isfinite(t)&np.isfinite(y)
    t,y=t[good],y[good]
    order=np.lexsort((y,t));t,y=t[order],y[order]
    if len(t) and np.any(np.diff(t)==0):
        frame=pd.DataFrame({'t':t,'y':y}).groupby('t',sort=True).y.median()
        t,y=frame.index.to_numpy(),frame.to_numpy()
    out=dict(measurement_version=cfg.version,period_days=float(period),input_cadences=len(t),
             status='missing',failure_reason='',primary_fit_supported=False,secondary_fit_supported=False)
    if not np.isfinite(period) or period<=0 or len(t)<20:
        out['failure_reason']='invalid_period' if not np.isfinite(period) or period<=0 else 'insufficient_finite_cadences'
        return out,pd.DataFrame()
    candidates=fit_candidates(t,y,period,group_id,cfg)
    fallback_width=min(cfg.fallback_width_days,cfg.max_width_fraction*period)
    primary=candidates[0] if candidates else dict(center=0.,width=fallback_width)
    separate=[c for c in candidates if abs(circular_delta(c['center'],primary['center']))*period > 2*(c['width']+primary['width'])]
    secondary=separate[0] if separate else dict(center=(primary['center']+.5)%1,width=primary['width'])
    sep=float((secondary['center']-primary['center'])%1)
    # Recheck local depths excluding the other event, on fit epochs only.
    all_ep=[]; summaries={}
    for event,geom,other,supported in [('primary',primary,secondary,bool(candidates)),('secondary',secondary,primary,bool(separate))]:
        center=geom['center'] if event=='primary' else primary['center']+sep
        ep=epoch_measurements(t,y,period,center,geom['width'],group_id,cfg,other=(other['center'],other['width']))
        ep['event']=event
        all_ep.append(ep)
        out.update({event+'_fit_supported':supported,event+'_center_phase':geom['center'],event+'_width_days':geom['width'],
                    event+'_fitted_center_phase':geom['center'] if supported else np.nan,
                    event+'_fitted_width_days':geom['width'] if supported else np.nan,
                    event+'_fallback_used':not supported,event+'_fallback_reason':'' if supported else 'no_positive_repeated_fit_candidate',
                    event+'_width_at_grid_edge':geom['width'] in [min(cfg.widths_days),max(w for w in cfg.widths_days if w<=cfg.max_width_fraction*period)]
                    if any(w<=cfg.max_width_fraction*period for w in cfg.widths_days) else True})
        for split in ['fit','held']:
            for label in ([event,'odd','even'] if event=='primary' else [event]):
                subset=ep[ep.split.eq(split)]
                if label in ['odd','even']: subset=subset[subset.parity.eq(label)]
                s=summary(subset,group_id,cfg);summaries[split+'_'+label]=s
                out.update({split+'_'+label+'_'+k:v for k,v in s.items()})
        out[event+'_expected_epochs']=len(ep)
        out[event+'_usable_epoch_fraction']=float(ep.usable.mean()) if len(ep) else np.nan
        out[event+'_left_coverage']=float(ep.left_coverage.mean()) if len(ep) else np.nan
        out[event+'_right_coverage']=float(ep.right_coverage.mean()) if len(ep) else np.nan
    out['primary_center_offset_phase']=float(circular_delta(primary['center'],old_center)) if candidates and np.isfinite(old_center) else np.nan
    out['secondary_phase_separation']=sep
    out['secondary_status']=secondary_status(summaries['held_primary'],summaries['held_secondary'],sep,
                                              secondary['width']/primary['width'],bool(separate),cfg)
    for event in ['primary','secondary']:
        a,b=summaries['fit_'+event],summaries['held_'+event]
        out[event+'_held_minus_fit_depth']=b['depth']-a['depth']
        out[event+'_held_to_fit_depth_ratio']=b['depth']/a['depth'] if a['depth']>0 else np.nan
    out['status']='measured' if candidates else 'fallback_only'
    out['failure_reason']='' if candidates else 'no_positive_repeated_fit_candidate'
    missing={k:'unavailable; see component reason/fallback/coverage' for k,v in out.items() if isinstance(v,float) and not np.isfinite(v)}
    out['missingness_json']=json.dumps(missing,sort_keys=True)
    return out,pd.concat(all_ep,ignore_index=True)
