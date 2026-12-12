"""Read-only input audit and deterministic PROPOSAL generation; no training/freeze.

Run from repository root: .venv/Scripts/python.exe scripts/design_phase2_splits.py
Outputs are confined to docs/phase2/split_design_v1. Any changed authoritative
input or new duplicate source/alias fails closed and requires design review.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_phase2_feature_table import NOMINAL_FEATURES, HYPOTHESIS_FEATURES

OUT = ROOT / 'docs/phase2/split_design_v1'
SEED = 20260906
TARGET = 'model_physical_target'
CLASSES = ['candidate_like', 'false_positive_eb_or_variable', 'reject_as_noise_or_artifact']
EMB = [f'cnn_embedding_{i:03d}' for i in range(128)]
VERSION = 'frozen_seed303_max_valid_input_v1'
EXPECTED = dict(zip(CLASSES, [1301, 327, 170]))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def numeric_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def generation_tensor_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode('ascii'))
    h.update(json.dumps(a.shape).encode('ascii'))
    h.update(a.tobytes())
    return h.hexdigest()


def read(name):
    path = ROOT / name
    return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')


def counts(frame, key):
    return pd.crosstab(frame[key], frame[TARGET]).reindex(columns=CLASSES, fill_value=0)


def collision_rows(mapping, kind):
    return [dict(kind=kind, key=k, hosts=';'.join(sorted(v)), host_count=len(v))
            for k, v in sorted(mapping.items()) if len(v) > 1]


def validate_proposal(proposal, ids, forced, alias_groups=()):
    assert proposal.epic_id.is_unique and set(proposal.epic_id) == set(ids)
    assert set(proposal.partition) == {'train', 'validation', 'test'}
    assignment = proposal.set_index('epic_id').partition
    assert assignment.loc[sorted(forced)].eq('train').all()
    for group in alias_groups:
        assert assignment.loc[list(group)].nunique() == 1
    for name, expected in [('validation', [260, 65, 40]), ('test', [260, 65, 40]), ('train', [781, 197, 90])]:
        assert counts(proposal, 'partition').loc[name].tolist() == expected


def make_proposal(f, forced):
    proposal = f[['epic_id', TARGET, 'canonical_evidence_class', 'campaign']].copy().reset_index(drop=True)
    proposal['partition'] = 'train'
    proposal['proposal_only'] = True
    proposal['group_id'] = proposal.epic_id
    proposal['encoder_historical_overlap'] = proposal.epic_id.isin(forced)
    for cls, n_hold in zip(CLASSES, [260, 65, 40]):
        pool = sorted(f.index[(f[TARGET] == cls) & ~f.index.isin(forced)],
                      key=lambda epic: hashlib.sha256(f'{SEED}:{cls}:{epic}'.encode()).hexdigest())
        assert len(pool) >= 2 * n_hold
        for part, ids in [('test', pool[:n_hold]), ('validation', pool[n_hold:2*n_hold])]:
            proposal.loc[proposal.epic_id.isin(ids), 'partition'] = part
    proposal = proposal.sort_values('epic_id').reset_index(drop=True)
    validate_proposal(proposal, f.index, forced)
    return proposal


def model_matrix(frame, policy, include_embeddings=False):
    """Select exactly reviewed columns; never infer inputs from dtypes or joins."""
    cols = policy['primary_allowlist'] + (policy['optional_embedding_allowlist'] if include_embeddings else [])
    assert len(cols) == len(set(cols))
    assert not set(cols) & {TARGET, 'epic_id', 'campaign', 'canonical_evidence_class'}
    return frame.loc[:, cols].copy()


def attach_partition(rows, proposal):
    """Use only on eligible-host views; unknown/held/conflicted hosts fail closed."""
    assert set(rows.epic_id) <= set(proposal.epic_id)
    return rows.merge(proposal[['epic_id', 'group_id', 'partition']], on='epic_id', validate='many_to_one')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    current = json.loads((ROOT / 'docs/phase2/phase2_feature_population_current.json').read_text())
    full_path = ROOT / current['feature_table']
    assert sha(full_path) == current['feature_table_sha256']
    f = read(current['feature_table']).set_index('epic_id', drop=False)
    assert len(f) == f.index.nunique() == 1798
    assert f[TARGET].value_counts().to_dict() == EXPECTED
    labels = read('data/phase2/phase2_expanded_label_table.parquet').set_index('epic_id')
    ledger = read('data/phase2/phase2_v1_feature_availability.csv').set_index('epic_id')
    eligible = labels.physical_loss_eligible & ~labels.cross_class_conflict
    assert len(ledger) == ledger.index.nunique() == 1807
    assert set(labels.index[eligible]) == set(ledger.index)
    assert set(ledger.index[ledger.feature_available_for_phase2_v1]) == set(f.index)
    unavailable = ledger[~ledger.feature_available_for_phase2_v1]
    assert len(unavailable) == 9 and not set(unavailable.index) & set(f.index)
    unavailable.to_csv(OUT / 'unavailable_hosts.csv')
    assert labels.loc[f.index, 'physical_loss_eligible'].all()
    assert not labels.loc[f.index, 'cross_class_conflict'].any()
    assert not f.canonical_evidence_class.isin(['uncertain_hold', 'cross_class_conflict']).any()
    assert f.canonical_evidence_class.equals(labels.loc[f.index, 'corrected_physical_class'].rename('canonical_evidence_class'))
    mapped = f.canonical_evidence_class.replace({'confirmed_planet': 'candidate_like'})
    assert mapped.equals(f[TARGET].rename('canonical_evidence_class'))
    assert int(f.canonical_evidence_class.eq('confirmed_planet').sum()) == 412
    assert np.isfinite(f[['cnn_probability', *EMB]].to_numpy(float)).all()
    assert f.cnn_probability.between(0, 1).all()
    assert f.cnn_valid_segment_count.gt(0).all()
    assert f.cnn_aggregation_version.eq(VERSION).all()
    model_path = ROOT / 'models/k2_nocrop_flux_seed46_split303.best.keras'
    assert sha(model_path) == current['cnn_model_sha256']
    assert f.cnn_model_sha256.eq(current['cnn_model_sha256']).all()
    assert f.cnn_embedding_layer.eq('global_average_pooling1d_2').all()
    assert f.cnn_embedding_dim.eq(128).all()
    assert f.period_search_mode.eq('label_blind_v1').all()
    statuses, scores, hashes = [], [], {}
    hashes[current['feature_table']] = sha(full_path)
    hashes[str(model_path.relative_to(ROOT))] = sha(model_path)
    for cohort in ['local949', 'remaining858']:
        paths = [f'data/phase2/phase2_{cohort}_feature_table.parquet',
                 f'data/phase2/phase2_{cohort}_cnn_scores.csv',
                 f'data/phase2/phase2_{cohort}_cnn_embeddings.npz',
                 f'docs/phase2/phase2_{cohort}_generation_status.csv']
        cf, cs, st = [read(paths[i]).set_index('epic_id', drop=False) for i in [0, 1, 3]]
        ids = sorted(set(cf.index) & set(f.index))
        assert cf.index.is_unique and cs.index.is_unique and st.index.is_unique
        for frame in [cf, cs, st]:
            np.testing.assert_allclose(frame.loc[ids, 'cnn_probability'], f.loc[ids, 'cnn_probability'], rtol=0, atol=1e-12)
            assert frame.loc[ids, 'cnn_aggregation_version'].eq(VERSION).all()
            assert frame.loc[ids, 'cnn_model_sha256'].eq(current['cnn_model_sha256']).all()
        np.testing.assert_array_equal(cf.loc[ids, EMB], f.loc[ids, EMB])
        assert not cs.loc[ids, 'cnn_inference_training'].any()
        assert not cs.loc[ids, 'cnn_weights_modified'].any()
        with np.load(ROOT / paths[2], allow_pickle=False) as bundle:
            bi = pd.Index(bundle['epic_id'].astype(str)).get_indexer(ids)
            assert (bi >= 0).all()
            np.testing.assert_array_equal(bundle['embedding'][bi], f.loc[ids, EMB].to_numpy(np.float32))
            np.testing.assert_array_equal(bundle['cnn_probability'][bi], f.loc[ids, 'cnn_probability'].to_numpy(np.float32))
            assert (bundle['aggregation_version'].astype(str) == VERSION).all()
            assert (bundle['model_sha256'].astype(str) == current['cnn_model_sha256']).all()
        st = st.loc[ids].copy()
        st['cohort'] = cohort
        statuses.append(st)
        scores.append(cs.loc[ids])
        hashes.update({name: sha(ROOT / name) for name in paths})
    s, score = pd.concat(statuses), pd.concat(scores)
    assert s.index.is_unique and set(s.index) == set(f.index)
    # Existing encoder training/selection exposure must not reach new holdouts.
    forced, exposure_rows = set(), []
    for part in ['train', 'val', 'test']:
        path = f'splits/seed303/meta_{part}.parquet'
        meta = read(path)
        overlap = set(meta.star_id) & set(f.index)
        # Historical test results also informed development; reserve all 49.
        forced |= overlap
        for epic in sorted(overlap):
            exposure_rows.append(dict(epic_id=epic, encoder_partition=part, model_physical_target=f.at[epic, TARGET]))
        hashes[path] = sha(ROOT / path)
    pd.DataFrame(exposure_rows).to_csv(OUT / 'encoder_exposure.csv', index=False)
    # Exact catalogue aliases only; no fuzzy merging of similar periods or names.
    cat = read('data/phase2/catalogues/phase2_k2_catalogue_rows.parquet')
    cat = cat[cat.epic_id.isin(f.index)]
    aliases = defaultdict(set)
    for row in cat.itertuples():
        for field in ['object_id', 'k2_name', 'raw_epic_hostname']:
            value = getattr(row, field)
            if pd.notna(value) and str(value).strip().lower() not in {'', 'nan', 'none', 'null'}:
                aliases[field + ':' + re.sub(r'\s+', '', str(value)).lower()].add(row.epic_id)
    alias_collisions = collision_rows(aliases, 'catalogue_alias')
    pd.DataFrame(alias_collisions, columns=['kind', 'key', 'hosts', 'host_count']).to_csv(OUT / 'alias_collisions.csv', index=False)
    source_hashes, source_paths, tensor_hashes, segment_hashes, source_numeric = [defaultdict(set) for _ in range(5)]
    segment_details, selected_rows, sources, tensor_hash_drift = [], [], [], []
    protected = json.loads((ROOT / 'docs/phase2/valid_input_aggregation_v1/protected_hashes.json').read_text())
    source_verified = {}
    source_numeric_cache = {}
    tx = np.load(ROOT / 'splits/infer_c5/X_infer.npy', mmap_mode='r')
    tm = read('splits/infer_c5/meta_infer.parquet')
    for n, (epic, row) in enumerate(s.iterrows()):
        for path, digest in json.loads(row.input_light_curve_sha256).items():
            source_hashes[digest].add(epic)
            source_paths[str(Path(path)).lower()].add(epic)
            if path not in source_verified:
                assert sha(Path(path)) == digest, path
                source_verified[path] = digest
                with fits.open(path, memmap=False) as hdul:
                    data = hdul[1].data
                    flux = next(c for c in ['FLUX', 'PDCSAP_FLUX', 'SAP_FLUX'] if c in data.names)
                    values = np.column_stack([data['TIME'], data[flux]]).astype('<f8')
                    values[np.isnan(values)] = np.nan
                    source_numeric_cache[path] = hashlib.sha256(values.tobytes()).hexdigest()
            source_numeric[source_numeric_cache[path]].add(epic)
            sources.append(dict(epic_id=epic, path=path, sha256=digest, time_flux_sha256=source_numeric_cache[path]))
        if row.tensor_status == 'reused':
            indices = tm.index[tm.star_id.eq(epic)].to_numpy()
            tensor = np.asarray(tx[indices, :, :1], dtype=np.float32)
            metadata = tm.loc[indices].reset_index(drop=True)
        else:
            path = ROOT / row.tensor_path
            assert sha(path) == protected[path.relative_to(ROOT).as_posix()]
            with np.load(path, allow_pickle=False) as b:
                assert set(b['input_light_curve_path'].astype(str)) == set(json.loads(row.input_light_curve_path)), epic
                actual_hash = numeric_sha(b['tensor'])
                if generation_tensor_sha(b['tensor']) != row.tensor_sha256 and actual_hash != row.tensor_sha256:
                    tensor_hash_drift.append(dict(epic_id=epic, status_hash=row.tensor_sha256, actual_numeric_hash=actual_hash))
                tensor = b['tensor'][:, :, :1].copy()
                metadata = pd.DataFrame({c: b[c] for c in ['start', 'end', 'seg_mid_time']})
        tensor_hashes[numeric_sha(tensor)].add(epic)
        excluded = set(json.loads(row.cnn_aggregation_provenance)['excluded_segment_indices'])
        chosen = score.loc[epic]
        match = (metadata.start.eq(chosen.cnn_best_segment_start) & metadata.end.eq(chosen.cnn_best_segment_end)
                 & np.isclose(metadata.seg_mid_time, chosen.cnn_best_segment_mid_time, rtol=0, atol=1e-8))
        selected = np.flatnonzero(match)
        assert len(selected) == 1, (epic, selected)
        selected = int(selected[0])
        assert selected not in excluded
        for i, segment in enumerate(tensor):
            h = numeric_sha(segment)
            segment_hashes[h].add(epic)
            segment_details.append(dict(epic_id=epic, segment=i, sha256=h, constant=bool(np.ptp(segment) == 0),
                                        excluded=i in excluded, selected=i == selected))
        selected_rows.append(dict(epic_id=epic, selected_segment=selected, selected_sha256=numeric_sha(tensor[selected]),
                                  embedding_sha256=numeric_sha(f.loc[epic, EMB].to_numpy(np.float32))))
        if (n + 1) % 300 == 0:
            print(f'audited sources/tensors {n + 1}/1798', flush=True)
    selected_frame = pd.DataFrame(selected_rows)
    pd.DataFrame(tensor_hash_drift, columns=['epic_id', 'status_hash', 'actual_numeric_hash']).to_csv(OUT / 'historical_tensor_hash_drift.csv', index=False)
    selected_frame.to_csv(OUT / 'selected_input_hashes.csv', index=False)
    pd.DataFrame(sources).to_csv(OUT / 'source_inventory.csv', index=False)
    collisions = []
    for kind, mapping in [('source_sha256', source_hashes), ('source_numeric_time_flux', source_numeric), ('source_path', source_paths),
                          ('full_host_tensor', tensor_hashes), ('segment', segment_hashes)]:
        collisions += collision_rows(mapping, kind)
    pd.DataFrame(collisions, columns=['kind', 'key', 'hosts', 'host_count']).to_csv(OUT / 'input_collisions.csv', index=False)
    duplicated_hashes = {h for h, hosts in segment_hashes.items() if len(hosts) > 1}
    details = pd.DataFrame(segment_details)
    details[details.sha256.isin(duplicated_hashes)].to_csv(OUT / 'colliding_segments.csv', index=False)
    scalar_collisions = f[f.cnn_probability.duplicated(keep=False)][['epic_id', TARGET, 'cnn_probability']].copy()
    scalar_collisions.reset_index(drop=True).merge(selected_frame, on='epic_id').to_csv(OUT / 'scalar_collisions.csv', index=False)
    assert selected_frame.embedding_sha256.nunique() == 1798
    assert selected_frame.selected_sha256.nunique() == 1798
    # Fail rather than silently break a newly discovered physical/source group.
    assert not alias_collisions, 'resolve cross-EPIC aliases before generating proposal'
    assert not collision_rows(source_hashes, 'source') and not collision_rows(source_paths, 'source')
    assert not collision_rows(source_numeric, 'source_numeric')
    assert not collision_rows(tensor_hashes, 'tensor')
    assert details.loc[details.sha256.isin(duplicated_hashes), 'constant'].all(), 'nonconstant shared inputs require grouping review'
    # Explicit reviewed scientific families, expanded to an exact on-disk allowlist.
    scientific = list(NOMINAL_FEATURES) + [f'{role}_{name}' for role in ['p_half', 'p', '2p'] for name in HYPOTHESIS_FEATURES]
    scientific += ['half_period_days', 'double_period_days', 'period_ambiguity_flag',
                   'validation_bls_duration_days', 'validation_cluster_center_phase',
                   'validation_period_bls_power', 'validation_period_event_support']
    base = sorted(set(scientific + ['cnn_probability']))
    allow = sorted(base + ['missing__' + c for c in base if 'missing__' + c in f])
    assert set(allow) <= set(f.columns)
    assert all(pd.api.types.is_numeric_dtype(f[c]) for c in allow)
    excluded_fields = sorted(set(f.columns) - set(allow) - set(EMB))
    dump('feature_policy.json', dict(primary_allowlist=allow, optional_embedding_allowlist=EMB,
         excluded_table_fields=excluded_fields, unknown_fields='deny',
         forbidden_join_fields=['catalogue periods/dispositions/objects', 'NASA dispositions', 'manual/GateVetter verdicts/reasons',
         'training roles', 'evidence tiers', 'identifiers/aliases/coordinates', 'provenance/acquisition/campaign',
         'physical_loss_eligible', 'cross_class_conflict', 'canonical_evidence_class', TARGET]))
    # Class-specific allocations preserve 90 noise training hosts and 40 per holdout.
    proposal = make_proposal(f, forced)
    proposal.to_csv(OUT / 'PROPOSAL_epic_split.csv', index=False)
    counts(proposal, 'partition').to_csv(OUT / 'proposal_class_counts.csv')
    counts(f, 'campaign').to_csv(OUT / 'class_by_campaign_combination.csv')
    campaigns = f[['epic_id', TARGET, 'campaign']].copy()
    campaigns['campaign'] = campaigns.campaign.map(json.loads)
    campaigns = campaigns.explode('campaign').fillna({'campaign': 'unknown'})
    counts(campaigns, 'campaign').to_csv(OUT / 'class_by_campaign_membership.csv')
    holdout_rows = []
    for campaign in sorted(set(campaigns.campaign) - {'unknown'}, key=int):
        held = set(campaigns.loc[campaigns.campaign == campaign, 'epic_id'])
        for part, ids in [('held_out', held), ('remaining', set(f.index) - held)]:
            cc = f.loc[sorted(ids), TARGET].value_counts()
            holdout_rows.append(dict(campaign=campaign, partition=part, hosts=len(ids), **{c:int(cc.get(c, 0)) for c in CLASSES}))
    pd.DataFrame(holdout_rows).to_csv(OUT / 'campaign_holdout_feasibility.csv', index=False)
    # Actual source filenames can differ from catalogue campaign membership.
    acquired = defaultdict(set)
    for r in sources:
        for code in re.findall(r'-c(\d{2,3})', r['path'].lower()):
            acquired[r['epic_id']].add(str(int(code[:2])))
    acq = f[['epic_id', TARGET]].copy()
    acq['source_campaigns'] = [json.dumps(sorted(acquired[e], key=int)) for e in f.index]
    counts(acq, 'source_campaigns').to_csv(OUT / 'class_by_acquired_campaign.csv')
    union = f[['epic_id', TARGET]].copy()
    union['campaigns_union'] = [json.dumps(sorted(set(json.loads(f.at[e, 'campaign'])) | acquired[e], key=int)) for e in f.index]
    union.to_csv(OUT / 'host_campaign_union.csv', index=False)
    union_long = union.assign(campaign=union.campaigns_union.map(json.loads)).explode('campaign')
    counts(union_long, 'campaign').to_csv(OUT / 'class_by_campaign_union_membership.csv')
    union_holdouts = []
    for campaign in sorted(set(union_long.campaign.dropna()), key=int):
        held = set(union_long.loc[union_long.campaign == campaign, 'epic_id'])
        for part, ids in [('held_out', held), ('remaining', set(f.index) - held)]:
            cc = f.loc[sorted(ids), TARGET].value_counts()
            union_holdouts.append(dict(campaign=campaign, partition=part, hosts=len(ids), **{c:int(cc.get(c, 0)) for c in CLASSES}))
    pd.DataFrame(union_holdouts).to_csv(OUT / 'campaign_union_holdout_feasibility.csv', index=False)
    prov = labels.loc[f.index, ['internal_present', 'catalogue_present', 'internal_positive_evidence_tier', 'internal_training_role']].copy()
    prov[TARGET] = f[TARGET]
    prov['cohort'] = s.loc[f.index, 'cohort']
    prov['tensor_status'] = s.loc[f.index, 'tensor_status']
    prov['partition'] = proposal.set_index('epic_id').partition
    prov.reset_index().to_csv(OUT / 'proposal_provenance_audit.csv', index=False)
    for col in ['internal_present', 'catalogue_present', 'cohort', 'tensor_status', 'internal_positive_evidence_tier', 'internal_training_role']:
        counts(prov.fillna({col: 'missing'}), col).to_csv(OUT / f'provenance_{col}.csv')
    missing = []
    for field in base:
        for origin, group in s.groupby(['cohort', 'tensor_status']):
            missing.append(dict(field=field, cohort=origin[0], tensor_status=origin[1], hosts=len(group), missing_fraction=float(f.loc[group.index, field].isna().mean())))
    pd.DataFrame(missing).to_csv(OUT / 'missingness_by_origin.csv', index=False)
    for name in ['data/phase2/phase2_expanded_label_table.parquet', 'data/phase2/phase2_v1_feature_availability.csv',
                 'data/phase2/catalogues/phase2_k2_catalogue_rows.parquet', 'docs/phase2/phase2_target_contract.json',
                 'docs/phase2/phase2_period_source_contract.json']:
        hashes[name] = sha(ROOT / name)
    assert all(sha(ROOT / name) == digest for name, digest in hashes.items())
    protected_changes = [name for name, digest in protected.items() if sha(ROOT / name) != digest]
    assert not protected_changes
    dump('protected_verification.json', dict(protected_files_checked=len(protected), changed=protected_changes))
    dump('input_hashes.json', hashes)
    dump('audit_summary.json', dict(proposal_only=True, seed=SEED, rows=len(f), target_counts=EXPECTED,
         confirmed_planets=412, unavailable_hosts=len(unavailable), encoder_exposed_hosts=len(forced),
         encoder_overlap_by_partition=pd.DataFrame(exposure_rows).encoder_partition.value_counts().to_dict(),
         unique_embeddings=selected_frame.embedding_sha256.nunique(), unique_selected_inputs=selected_frame.selected_sha256.nunique(),
         unique_scalar_probabilities=f.cnn_probability.nunique(), source_files_verified=len(source_verified),
         segment_count=len(details), collision_groups=len(duplicated_hashes),
         cross_host_colliding_segments=int(details.sha256.isin(duplicated_hashes).sum()),
         primary_features=len(allow), optional_embeddings=len(EMB), aggregation_version=VERSION,
         historical_status_tensor_hash_mismatches=len(tensor_hash_drift),
         no_training=True, no_final_split_frozen=True, protected_input_hashes_unchanged=True))
    print((OUT / 'audit_summary.json').read_text())


if __name__ == '__main__':
    main()
