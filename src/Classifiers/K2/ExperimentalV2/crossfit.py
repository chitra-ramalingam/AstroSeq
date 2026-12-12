"""Geometry-refitting cross-fit diagnostics; no independent period discovery.

Only within-draw fit flux selects geometry. Across-draw identity matching is
descriptive and never feeds a refit or changes any held measurement.
"""
import json
import numpy as np
import pandas as pd
from .harmonic_measurements import Config, stable_int, circular_delta, fit_candidates, epoch_measurements, summary, secondary_status


def assignments(blocks, group_id, repeat, cfg=Config()):
    return np.array([stable_int(f'{cfg.seed}|{group_id}|crossfit|{repeat}|{int(b)}') % cfg.held_modulus for b in blocks])


def geometry_draw(t, y, period, group_id, repeat, fold, cfg=Config()):
    blocks=np.floor(t/cfg.block_days).astype(np.int64)
    unique=np.unique(blocks)
    excluded=unique[assignments(unique,group_id,repeat,cfg)==fold]
    fitting=np.setdiff1d(unique,excluded)
    # Slice before fitting: excluded flux cannot even influence finite filtering.
    mask=np.isin(blocks,fitting)
    candidates=fit_candidates(t[mask],y[mask],period,group_id,cfg,fitting_blocks=fitting)
    primary=candidates[0] if candidates else None
    secondary=next((c for c in candidates if abs(circular_delta(c['center'],primary['center']))*period > 2*(c['width']+primary['width'])),None) if primary else None
    rows=[]
    for event,g,other in [('primary',primary,secondary),('secondary',secondary,primary)]:
        row=dict(repeat=repeat,fold=fold,event=event,fit_blocks=json.dumps(fitting.tolist()),excluded_blocks=json.dumps(excluded.tolist()),
                 detected=g is not None,center_phase=np.nan,width_days=np.nan,width_at_grid_edge=False,
                 held_depth=np.nan,held_ci_low=np.nan,held_ci_high=np.nan,held_blocks='[]',n_independent_blocks=0,
                 n_fit_event_blocks=0,usable=False,reason='no_positive_repeated_fit_candidate',odd_depth=np.nan,even_depth=np.nan,
                 odd_reason='no_positive_repeated_fit_candidate',even_reason='no_positive_repeated_fit_candidate')
        if g is not None:
            widths=[w for w in cfg.widths_days if w<=cfg.max_width_fraction*period]
            row.update(center_phase=g['center'],width_days=g['width'],width_at_grid_edge=g['width'] in [min(widths),max(widths)])
            fit_ep=epoch_measurements(t[mask],y[mask],period,g['center'],g['width'],group_id,cfg,other=(other['center'],other['width']) if other else None)
            row['n_fit_event_blocks']=int(fit_ep.loc[fit_ep.usable,'block_id'].nunique())
            hm=np.isin(blocks,excluded)
            ep=epoch_measurements(t[hm],y[hm],period,g['center'],g['width'],group_id,cfg,other=(other['center'],other['width']) if other else None)
            s=summary(ep,group_id,cfg)
            row.update(n_independent_blocks=s['n_blocks'],held_blocks=json.dumps(sorted(ep.loc[ep.usable,'block_id'].unique().tolist())),reason=s['reason'])
            if row['n_fit_event_blocks']<cfg.min_uncertainty_blocks:
                row['reason']='insufficient_independent_fitting_support'
            elif not s['reason']:
                row.update(held_depth=s['depth'],held_ci_low=s['ci_low'],held_ci_high=s['ci_high'],usable=True)
            for parity in ['odd','even']:
                ps=summary(ep[ep.parity.eq(parity)],group_id,cfg)
                if row['n_fit_event_blocks']<cfg.min_uncertainty_blocks:
                    ps['reason']='insufficient_independent_fitting_support'
                row[parity+'_reason']=ps['reason']
                if not ps['reason']:row[parity+'_depth']=ps['depth']
        rows.append(row)
    return rows


def measure_crossfit(time, flux, period, group_id, cfg=Config()):
    t=np.asarray(time,float); y=np.asarray(flux,float)
    if t.shape!=y.shape:raise ValueError('time_flux_shape_mismatch')
    # Retain nonfinite flux timestamps; filtering is strictly local to fitting blocks.
    mask=np.isfinite(t);t,y=t[mask],y[mask]
    frame=pd.DataFrame({'t':t,'y':y}).groupby('t',sort=True).y.median()
    t,y=frame.index.to_numpy(),frame.to_numpy()
    if not np.isfinite(period) or period<=0:raise ValueError('invalid_period')
    draws=pd.DataFrame([row for r in range(cfg.crossfit_repeats) for f in range(cfg.held_modulus)
                        for row in geometry_draw(t,y,period,group_id,r,f,cfg)])
    out=dict(measurement_version='2.1.0-experimental',period_days=period,group_id=group_id,n_input_blocks=len(np.unique(np.floor(t/cfg.block_days))))
    # First jointly detected draw is a deterministic reporting anchor, NOT fit input.
    paired=draws.pivot(index=['repeat','fold'],columns='event',values='center_phase').dropna()
    anchor=paired.iloc[0] if len(paired) else None
    draws['identity_switched']=False
    draws['identity_comparable']=False
    if anchor is not None:
        for (r,f),pair in paired.iterrows():
            direct=sum(abs(circular_delta(pair[e],anchor[e])) for e in ['primary','secondary'])
            swapped=abs(circular_delta(pair.primary,anchor.secondary))+abs(circular_delta(pair.secondary,anchor.primary))
            m=draws.repeat.eq(r)&draws.fold.eq(f)
            draws.loc[m,'identity_comparable']=True
            draws.loc[m,'identity_switched']=swapped<direct
    for event in ['primary','secondary']:
        d=draws[draws.event.eq(event)];det=d[d.detected];good=d[d.usable]
        comparable=d[d.identity_comparable]
        switch=float(comparable.identity_switched.mean()) if len(comparable) else np.nan
        center_disp=np.nan; width_disp=np.nan; edge=np.nan
        if len(det):
            resultant=abs(np.mean(np.exp(2j*np.pi*det.center_phase)))
            center_disp=float(np.sqrt(-2*np.log(np.clip(resultant,1e-15,1)))/(2*np.pi))
            width_disp=float(det.width_days.std(ddof=0));edge=float(det.width_at_grid_edge.mean())
        blocks=set(b for values in good.held_blocks for b in json.loads(values))
        insufficient=len(good)<cfg.min_usable_draws or len(blocks)<cfg.min_uncertainty_blocks
        unstable=(len(det)<2 or len(det)/len(d)<cfg.min_detection_frequency or
                  center_disp*period>cfg.max_center_dispersion_widths*det.width_days.median() or
                  width_disp>cfg.max_width_relative_dispersion*det.width_days.median() or edge>cfg.max_grid_edge_frequency)
        unresolved=bool(np.isfinite(switch) and switch>cfg.max_identity_switch_frequency)
        reason='|'.join(s for s,b in [('insufficient_independent_support',insufficient),('geometry_unstable',unstable),('unresolved_event_identity',unresolved)] if b)
        metrics=dict(circular_center_dispersion=center_disp,width_dispersion_days=width_disp,grid_edge_frequency=edge,
                     event_detection_frequency=len(det)/len(d),identity_switch_frequency=switch,n_identity_comparable_draws=len(comparable),
                     n_usable_draws=len(good),n_independent_blocks=len(blocks),geometry_unstable=bool(unstable),
                     insufficient_independent_support=bool(insufficient),unresolved_event_identity=unresolved,geometry_status=reason or 'stable_crossfit',
                     held_depth_distribution_json=json.dumps(good.held_depth.tolist()),depth=np.nan,interval_low=np.nan,interval_high=np.nan)
        if not reason:
            metrics.update(depth=float(good.held_depth.median()),interval_low=float(good.held_ci_low.quantile(.025)),interval_high=float(good.held_ci_high.quantile(.975)))
        out.update({event+'_'+k:v for k,v in metrics.items()})
    out['secondary_status']='abstained'
    if out['primary_geometry_status']=='stable_crossfit' and out['secondary_geometry_status']=='stable_crossfit':
        stats=lambda e:dict(depth=out[e+'_depth'],ci_low=out[e+'_interval_low'],ci_high=out[e+'_interval_high'])
        sep=float((anchor.secondary-anchor.primary)%1)
        p=draws[draws.event.eq('primary')].width_days.median();s=draws[draws.event.eq('secondary')].width_days.median()
        out['secondary_status']=secondary_status(stats('primary'),stats('secondary'),sep,s/p,True,cfg)
    if out['secondary_status'] in ['repeated_primary_or_equal_depth_binary_ambiguous','unresolved_event_identity']:
        out['primary_unresolved_event_identity']=out['secondary_unresolved_event_identity']=True
    return out,draws
