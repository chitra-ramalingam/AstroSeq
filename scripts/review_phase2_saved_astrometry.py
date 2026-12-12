"""Review saved coordinate screening evidence; no FITS or full audit reread."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.close_phase2_split_blockers import OUT,SAVED,dump


def main():
    pairs=pd.read_csv(OUT/'nearby_pair_review.csv')
    cat=pd.read_parquet(ROOT/'data/phase2/catalogues/phase2_k2_catalogue_rows.parquet')
    pos=pd.read_csv(OUT/'coordinate_evidence.csv')
    selected=pd.read_csv(SAVED/'selected_input_hashes.csv').set_index('epic_id')
    identities=pd.read_csv(OUT/'cross_identification_evidence.csv')
    proposal=pd.read_csv(SAVED/'PROPOSAL_epic_split.csv').set_index('epic_id')
    rows=[]
    for pair in pairs.itertuples():
        a,b=pair.epic_a,pair.epic_b
        entry=pair._asdict()
        entry.pop('Index',None)
        # Correct orientation of source labels in the original screen output.
        a_sources=set(pos.loc[pos.epic_id.eq(a),'coordinate_source'])
        if entry['coordinate_source_a'] not in a_sources:
            entry['coordinate_source_a'],entry['coordinate_source_b']=entry['coordinate_source_b'],entry['coordinate_source_a']
        assert entry['coordinate_source_a'] in a_sources
        assert entry['coordinate_source_b'] in set(pos.loc[pos.epic_id.eq(b),'coordinate_source'])
        pa=sorted(set(cat.loc[cat.epic_id.eq(a),'period_days'].dropna()))
        pb=sorted(set(cat.loc[cat.epic_id.eq(b),'period_days'].dropna()))
        entry.update(catalogue_periods_a=json.dumps(pa),catalogue_periods_b=json.dumps(pb),
            min_relative_catalogue_period_difference=min(abs(x-y)/max(x,y) for x in pa for y in pb) if pa and pb else None,
            selected_input_identical=selected.at[a,'selected_sha256']==selected.at[b,'selected_sha256'],
            embedding_identical=selected.at[a,'embedding_sha256']==selected.at[b,'embedding_sha256'],
            crosses_proposal_partitions=proposal.at[a,'partition']!=proposal.at[b,'partition'],
            confirmed_same_star_alias=False,
            decision='unresolved_identity_or_contamination; no host merge',
            missing_evidence='Epoch/proper-motion-aware independent Gaia/2MASS/TIC source-ID crossmatch for both EPICs; if distinct sources, aperture/centroid or pixel-level signal-localization evidence to assess shared contamination',
            interim_split_action='block_freeze' if proposal.at[a,'partition']!=proposal.at[b,'partition'] else 'already_same_partition; retain_pending_adjudication')
        rows.append(entry)
    reviewed=pd.DataFrame(rows)
    reviewed.to_csv(OUT/'alias_pair_adjudication.csv',index=False)
    variations=[]
    for epic,g in pos.groupby('epic_id'):
        ra,dec=np.deg2rad(g.ra.to_numpy()),np.deg2rad(g.dec.to_numpy())
        xyz=np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
        chord=np.max(np.linalg.norm(xyz[:,None]-xyz[None,:],axis=2))
        sep=float(np.rad2deg(2*np.arcsin(min(1.,chord/2)))*3600)
        variations.append(dict(epic_id=epic,max_coordinate_span_arcsec=sep,records=len(g),
            requires_epoch_or_proper_motion_reconciliation=sep>5))
    pd.DataFrame(variations).to_csv(OUT/'within_host_coordinate_spans.csv',index=False)
    near_ids=set(reviewed.epic_a)|set(reviewed.epic_b)
    cat[cat.epic_id.isin(near_ids)][['epic_id','object_id','k2_name','raw_disposition','period_days','raw_disposition_reference']].drop_duplicates().to_csv(OUT/'nearby_host_catalogue_evidence.csv',index=False)
    summary=dict(status_hash_blocker='resolved_published_metadata_only',astrometric_alias_blocker='unresolved',
        freeze_ready=False,split_frozen=False,models_trained=False,proposal_regenerated=False,
        confirmed_alias_pairs=0,unresolved_nearby_pairs=len(reviewed),
        unresolved_pairs_crossing_partitions=int(reviewed.crosses_proposal_partitions.sum()),
        unresolved_pairs_already_same_partition=int((~reviewed.crosses_proposal_partitions).sum()),
        populated_independent_source_id_hosts=0,
        coordinate_span_above_5arcsec_hosts=sum(r['requires_epoch_or_proper_motion_reconciliation'] for r in variations),
        local_evidence_decision='Astrometric identity follow-up is required; exact-source uniqueness does not exclude shared astrophysical signals or blends.',
        missing_evidence=reviewed.missing_evidence.iloc[0],
        catalogue_periods_for_audit_only=True,full_audit_repeated=False)
    dump('blocker_decision.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
