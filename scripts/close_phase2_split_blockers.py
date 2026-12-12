"""Targeted metadata/astrometry follow-up. Never trains or regenerates features.

Default stages the verified status correction and audits local FITS headers.
--publish-status applies only the 470 checked CSV tensor_sha256 cells.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.design_phase2_splits import sha, numeric_sha

OUT = ROOT / 'docs/phase2/split_blocker_resolution_v1'
SAVED = ROOT / 'docs/phase2/split_design_v1'
STATUS = ROOT / 'docs/phase2/phase2_local949_generation_status.csv'


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')


def status_reconciliation(publish=False):
    publication = OUT / 'status_publication.json'
    if publication.exists():
        record = json.loads(publication.read_text())
        assert sha(STATUS) == record['new_status_sha256']
        print('Published status already matches versioned reconciliation; no mutation.')
        return
    drift = pd.read_csv(SAVED / 'historical_tensor_hash_drift.csv').set_index('epic_id')
    repair = pd.read_csv(ROOT / 'docs/phase2/phase2_generated470_repair_status.csv').set_index('epic_id')
    protected = json.loads((ROOT / 'docs/phase2/valid_input_aggregation_v1/protected_hashes.json').read_text())
    pub = json.loads((ROOT / 'docs/phase2/valid_input_aggregation_v1/publication.json').read_text())
    status_before = sha(STATUS)
    assert status_before == pub['output_hashes'][STATUS.relative_to(ROOT).as_posix()]
    old_text = STATUS.read_text(encoding='utf-8')
    rows = list(csv.DictReader(io.StringIO(old_text)))
    assert len(drift) == 470 and set(drift.index) == set(repair.index)
    reconciled = []
    for row in rows:
        epic = row['epic_id']
        if epic not in drift.index:
            continue
        path = ROOT / row['tensor_path']
        digest = sha(path)
        assert digest == protected[path.relative_to(ROOT).as_posix()], epic
        assert row['tensor_path'] == repair.at[epic, 'tensor_path']
        with np.load(path, allow_pickle=False) as bundle:
            actual = numeric_sha(bundle['tensor'])
        assert actual == drift.at[epic, 'actual_numeric_hash'] == repair.at[epic, 'tensor_sha256_numeric_bytes'], epic
        assert row['tensor_sha256'] == drift.at[epic, 'status_hash'] and actual != row['tensor_sha256']
        reconciled.append(dict(epic_id=epic, tensor_path=row['tensor_path'],
             historical_status_tensor_sha256=row['tensor_sha256'], current_tensor_sha256=actual,
             tensor_file_sha256=digest, hash_definition='SHA256 float32 C-order whole tensor numeric bytes',
             authoritative_numeric_record='docs/phase2/phase2_generated470_repair_status.csv',
             authoritative_file_record='docs/phase2/valid_input_aggregation_v1/protected_hashes.json',
             frozen_feature_provenance_rule='historical tensor hash retained in immutable feature table; resolve current hash through this ledger'))
        row['tensor_sha256'] = actual
    assert len(reconciled) == 470
    pd.DataFrame(reconciled).to_csv(OUT / 'tensor_hash_reconciliation.csv', index=False)
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    staged = OUT / 'STAGED_phase2_local949_generation_status.csv'
    staged.write_text(output.getvalue(), encoding='utf-8')
    old_rows = list(csv.DictReader(io.StringIO(old_text)))
    new_rows = list(csv.DictReader(io.StringIO(staged.read_text())))
    changes = [(a['epic_id'], k) for a, b in zip(old_rows, new_rows) for k in a if a[k] != b[k]]
    assert len(old_rows) == len(new_rows) == 949
    assert set(changes) == {(epic, 'tensor_sha256') for epic in drift.index}
    kept = {name:sha(ROOT / name) for name in pub['output_hashes'] if name.startswith('data/')}
    plan = dict(stale_cells_reconciled=470, genuine_mismatches=0,
        old_status_sha256=status_before, new_status_sha256=sha(staged),
        tensor_files_checked=470, both_authoritative_records_agree=True,
        only_changed_field='tensor_sha256', unaffected_rows=479,
        preserved_data_output_hashes=kept,
        supersedes_status_hash_in='docs/phase2/valid_input_aggregation_v1/publication.json',
        immutable_feature_provenance_override='tensor_hash_reconciliation.csv',
        historical_backup='BEFORE_phase2_local949_generation_status.csv')
    dump('status_reconciliation_plan.json', plan)
    if publish:
        backup = OUT / plan['historical_backup']
        if not backup.exists():
            shutil.copyfile(STATUS, backup)
        assert sha(backup) == status_before
        shutil.copyfile(staged, STATUS)
        assert sha(STATUS) == plan['new_status_sha256']
        assert all(sha(ROOT / name) == digest for name, digest in kept.items())
        plan['state'] = 'published_metadata_only'
        dump('status_publication.json', plan)
    print(f'470 status hashes verified against actual tensors and both authoritative records; published={publish}')


def clean_id(value):
    if value is None or str(value).strip().lower() in {'', 'none', 'nan', '0', 'null'}:
        return ''
    return re.sub(r'\s+', '', str(value)).lower()


def astrometry():
    inventory = pd.read_csv(SAVED / 'source_inventory.csv')
    proposal = pd.read_csv(SAVED / 'PROPOSAL_epic_split.csv').set_index('epic_id')
    positions, id_rows = [], []
    header_cache = {}
    for row in inventory.itertuples():
        if row.path not in header_cache:
            header_cache[row.path] = fits.getheader(row.path, 0)
        h = header_cache[row.path]
        assert str(h['KEPLERID']) == row.epic_id.split('_')[1], row.epic_id
        ra, dec = h.get('RA_OBJ'), h.get('DEC_OBJ')
        if ra is not None and dec is not None and np.isfinite([ra, dec]).all():
            positions.append(dict(epic_id=row.epic_id, ra=float(ra), dec=float(dec),
                 coordinate_source=row.path, coordinate_kind='FITS_target_header',
                 reference_frame=str(h.get('RADESYS', 'unknown')), equinox=str(h.get('EQUINOX', 'unknown')),
                 epoch='not_supplied', pmra=str(h.get('PMRA', '')), pmdec=str(h.get('PMDEC', ''))))
        for key in ['TMINDEX', 'GAIAID', 'GAIA_ID', 'GAIA_DR2', 'GAIA_DR3', 'TICID', '2MASS']:
            value = clean_id(h.get(key))
            if value:
                id_rows.append(dict(epic_id=row.epic_id, identifier_namespace=key, identifier=value, source=row.path))
    # Exact catalogue object/name links, never proximity-based catalogue joining.
    cat = pd.read_parquet(ROOT / 'data/phase2/catalogues/phase2_k2_catalogue_rows.parquet')
    cat = cat[cat.epic_id.isin(proposal.index)]
    names = defaultdict(set)
    for r in cat.itertuples():
        for field in ['object_id', 'k2_name', 'raw_epic_hostname']:
            value = clean_id(getattr(r, field))
            if value:
                names[value].add(r.epic_id)
                id_rows.append(dict(epic_id=r.epic_id, identifier_namespace='catalogue_name', identifier=value, source='phase2_k2_catalogue_rows.parquet'))
    combined = pd.read_csv(ROOT / 'CombinedExoplanetData.csv', usecols=['hostname','pl_name','ra','dec'], low_memory=False)
    for r in combined.drop_duplicates().itertuples():
        epics = set()
        for value in [r.hostname, r.pl_name]:
            epics |= names.get(clean_id(value), set())
        match = re.fullmatch(r'EPIC[ _]*(\d+)', str(r.hostname), re.I)
        if match and 'EPIC_' + match[1] in proposal.index:
            epics.add('EPIC_' + match[1])
        if len(epics) == 1 and pd.notna(r.ra) and pd.notna(r.dec):
            epic = next(iter(epics))
            positions.append(dict(epic_id=epic, ra=float(r.ra), dec=float(r.dec), coordinate_source='CombinedExoplanetData.csv:' + str(r.pl_name),
                coordinate_kind='catalogue_exact_name_join', reference_frame='not_supplied', equinox='not_supplied', epoch='not_supplied', pmra='', pmdec=''))
        elif len(epics) > 1:
            for epic in epics:
                id_rows.append(dict(epic_id=epic, identifier_namespace='ambiguous_exact_catalogue_join', identifier=clean_id(r.pl_name), source='CombinedExoplanetData.csv'))
    pos = pd.DataFrame(positions).drop_duplicates(['epic_id','ra','dec','coordinate_source']).reset_index(drop=True)
    pos.to_csv(OUT / 'coordinate_evidence.csv', index=False)
    identities = pd.DataFrame(id_rows).drop_duplicates()
    identities.to_csv(OUT / 'cross_identification_evidence.csv', index=False)
    assert set(pos.epic_id) == set(proposal.index), 'missing coordinate coverage'
    ra, dec = np.deg2rad(pos.ra.to_numpy()), np.deg2rad(pos.dec.to_numpy())
    xyz = np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
    pairs = defaultdict(list)
    for i, j in cKDTree(xyz).query_pairs(2*np.sin(np.deg2rad(30/3600)/2)):
        a,b = pos.iloc[i],pos.iloc[j]
        if a.epic_id == b.epic_id:
            continue
        sep = np.rad2deg(2*np.arcsin(np.linalg.norm(xyz[i]-xyz[j])/2))*3600
        key = tuple(sorted([a.epic_id,b.epic_id]))
        source_a, source_b = (a.coordinate_source,b.coordinate_source) if a.epic_id == key[0] else (b.coordinate_source,a.coordinate_source)
        pairs[key].append((float(sep), source_a,source_b))
    same_ids = []
    for (namespace,value),g in identities.groupby(['identifier_namespace','identifier']):
        hosts = sorted(set(g.epic_id))
        if len(hosts)>1:
            same_ids.append(dict(namespace=namespace, identifier=value, hosts=';'.join(hosts)))
    pd.DataFrame(same_ids,columns=['namespace','identifier','hosts']).to_csv(OUT / 'shared_identifiers.csv',index=False)
    pair_rows=[]
    for (a,b),evidence in sorted(pairs.items()):
        sep,srca,srcb = min(evidence)
        shared = [r for r in same_ids if a in r['hosts'].split(';') and b in r['hosts'].split(';')]
        pair_rows.append(dict(epic_a=a,epic_b=b,min_separation_arcsec=sep,coordinate_source_a=srca,coordinate_source_b=srcb,
            partition_a=proposal.at[a,'partition'],partition_b=proposal.at[b,'partition'],shared_identifiers=json.dumps(shared),
            decision='review_required_no_merge_from_proximity_alone'))
    pd.DataFrame(pair_rows,columns=['epic_a','epic_b','min_separation_arcsec','coordinate_source_a','coordinate_source_b','partition_a','partition_b','shared_identifiers','decision']).to_csv(OUT / 'nearby_pair_review.csv',index=False)
    summary=dict(hosts_with_coordinates=pos.epic_id.nunique(), fits_headers_read=len(header_cache),
       coordinate_records=len(pos),coordinate_records_by_kind=pos.coordinate_kind.value_counts().to_dict(),
       cross_identifiers_by_namespace=identities.groupby('identifier_namespace').epic_id.nunique().to_dict(),
       pairs_within_30_arcsec=len(pairs), shared_identifier_groups=len(same_ids),
       screening_radius_arcsec=30, proximity_is_identity=False, full_input_audit_repeated=False)
    dump('astrometry_screen_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--publish-status',action='store_true')
    parser.add_argument('--status-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    status_reconciliation(args.publish_status)
    if not args.status_only:
        astrometry()
