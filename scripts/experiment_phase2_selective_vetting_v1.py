"""One predeclared, training-OOF margin experiment; no test access or v1 refit."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/phase2/baseline_v1'
OUT = ROOT / 'experiments/phase2/selective_vetting_v1_20260919'
CLASSES = ['candidate_like', 'false_positive_eb_or_variable', 'reject_as_noise_or_artifact']
GRID = [i / 100 for i in range(0, 100, 5)]
SEED = 20260908


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def margins(scores):
    ordered = np.sort(scores, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def select_threshold(scores):
    # Deliberately accepts no labels.
    workloads = [{'threshold': t, 'review_count': int((margins(scores) < t).sum()),
                  'review_fraction': float((margins(scores) < t).mean())} for t in GRID]
    eligible = [r for r in workloads if r['review_fraction'] >= .2]
    if not eligible:
        raise RuntimeError('Predeclared grid cannot achieve benchmark; no replacement rule permitted')
    return eligible[0]['threshold'], workloads


def metrics(y, pred, margin, threshold):
    accept = margin >= threshold
    n = len(y)
    counts = {'hosts': n, 'accepted': int(accept.sum()), 'review': int((~accept).sum()),
              'accepted_errors': int((accept & (pred != y)).sum())}
    specs = {'automatic_coverage': ('accepted', 'hosts'), 'review_fraction': ('review', 'hosts'),
             'accepted_error_rate': ('accepted_errors', 'accepted')}
    for k, c in enumerate(CLASSES):
        counts[c + '__support'] = int((y == k).sum())
        counts[c + '__accepted_predictions'] = int((accept & (pred == k)).sum())
        counts[c + '__accepted_true'] = int((accept & (pred == k) & (y == k)).sum())
        counts[c + '__review'] = int((~accept & (y == k)).sum())
        specs[c + '__precision'] = (c + '__accepted_true', c + '__accepted_predictions')
        specs[c + '__recall_full_support'] = (c + '__accepted_true', c + '__support')
        specs[c + '__review_fraction'] = (c + '__review', c + '__support')
    for k, label in [(1, 'eb'), (2, 'noise')]:
        counts['candidate_contaminants_' + label] = int((accept & (pred == 0) & (y == k)).sum())
        counts['true_candidates_accepted_as_' + label] = int((accept & (y == 0) & (pred == k)).sum())
        specs['candidate_contamination_' + label] = ('candidate_contaminants_' + label, CLASSES[0] + '__accepted_predictions')
        specs['true_candidates_accepted_as_' + label + '_fraction'] = ('true_candidates_accepted_as_' + label, CLASSES[0] + '__support')
    counts['candidate_contaminants_total'] = counts['candidate_contaminants_eb'] + counts['candidate_contaminants_noise']
    specs['candidate_contamination_total'] = ('candidate_contaminants_total', CLASSES[0] + '__accepted_predictions')
    rates = {key: counts[a] / counts[b] if counts[b] else None for key, (a, b) in specs.items()}
    return {'counts': counts, 'rates': rates, 'rate_denominators': {key: list(pair) for key, pair in specs.items()}}


def bootstrap(y, pred, margin, groups, threshold, repetitions=5000):
    unique = np.unique(groups)
    blocks = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(20260919)
    samples = {'no_abstention': [], 'locked_rule': [], 'paired_difference': []}
    for _ in range(repetitions):
        indices = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        a = metrics(y[indices], pred[indices], margin[indices], 0)['rates']
        b = metrics(y[indices], pred[indices], margin[indices], threshold)['rates']
        samples['no_abstention'].append(a)
        samples['locked_rule'].append(b)
        samples['paired_difference'].append({k: b[k] - a[k] if a[k] is not None and b[k] is not None else None for k in a})
    result = {}
    for policy, rows in samples.items():
        result[policy] = {}
        for key in rows[0]:
            values = [r[key] for r in rows if r[key] is not None]
            result[policy][key] = {'lower': float(np.percentile(values, 2.5)) if values else None,
                                   'upper': float(np.percentile(values, 97.5)) if values else None,
                                   'valid_replicates': len(values)}
    return result


def main():
    if OUT.exists():
        raise FileExistsError(f'Refusing overwrite: {OUT}')
    OUT.mkdir(parents=True)
    config = json.loads((BASE / 'configuration.json').read_text())
    params = dict(config['parameters'], iterations=599)
    params.pop('auto_class_weights')
    protocol = {'declared_at_utc': now(), 'features': 'exact saved full_catboost v1 325-feature order',
                'threshold_grid': GRID, 'selection': 'smallest grid threshold with OOF review fraction >= 0.20, using scores only',
                'benchmark': '20% is provisional, not an established user requirement',
                'rule': 'accept argmax if largest minus second-largest score >= t; else uncertain_hold',
                'scores': 'saved/predict_proba class scores, not asserted calibrated probabilities; no fourth physical class',
                'folds': '5 StratifiedGroupKFold shuffle=True random_state=20260908 on eligible hosts sorted by epic_id; exposed components always fitting-only',
                'learner': params, 'class_weights': 'max fitting class count / fitting class count, independently per fold',
                'preprocessing': 'float64; infinities to NaN; CatBoost Min; borders learned on fold fitting rows only',
                'stopping': 'exactly 599 trees, no eval_set, early stopping, hyperparameter search or validation refit',
                'validation': 'load immutable saved model; verify saved validation scores against model; apply locked threshold once to all 364 hosts',
                'intervals': '5000 whole-group percentile bootstrap replicates, seed 20260919, 95% pointwise intervals for all rates and paired rate differences; fixed threshold, no model refitting',
                'denominators': 'candidate recovery and per-class accepted recall use ALL true class members, including review; no assumed review corrections',
                'scope': 'exploratory: validation informed earlier development; no test access, harmonic or period investigations, policy deployment or other rule'}
    dump('protocol.json', protocol)
    (OUT / 'PROTOCOL.md').write_text('# Predeclared selective-vetting protocol\n\n' + '\n\n'.join(f'**{k}**: {v}' for k, v in protocol.items()) + '\n', encoding='utf-8')
    paths = [BASE / 'configuration.json', BASE / 'development_assignments.csv',
             BASE / 'full_catboost/features.json', BASE / 'full_catboost/model.cbm',
             BASE / 'full_catboost/validation_predictions.csv',
             ROOT / 'docs/phase2/split_design_v1/encoder_exposure.csv']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    dump('input_hashes.json', hashes)
    dump('dependency_versions.json', {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'catboost', 'scikit-learn', 'pyarrow']})
    features = json.loads(paths[2].read_text())
    assert len(features) == len(set(features)) == 325
    assignments = pd.read_csv(paths[1])
    assert set(assignments.partition) == {'train', 'validation'}
    train = assignments[assignments.partition.eq('train')].sort_values('epic_id').reset_index(drop=True)
    val_rows = assignments[assignments.partition.eq('validation')].copy()
    assert len(train) == 1071 and len(val_rows) == 364 and assignments.epic_id.is_unique
    assert not set(train.group_id) & set(val_rows.group_id)
    exposed = set(pd.read_csv(paths[-1]).epic_id)
    assert len(exposed) == 49 and exposed <= set(train.epic_id)
    forced_groups = set(train.loc[train.epic_id.isin(exposed), 'group_id'])
    forced = train.group_id.isin(forced_groups).to_numpy()
    y = train.model_physical_target.map(dict(zip(CLASSES, range(3)))).to_numpy(dtype=int)
    eligible = np.flatnonzero(~forced)
    folds = np.full(len(train), -1)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, hold) in enumerate(splitter.split(np.zeros(len(eligible)), y[eligible], train.group_id.to_numpy()[eligible])):
        folds[eligible[hold]] = fold
    manifest = train.copy()
    manifest['historically_cnn_exposed'] = train.epic_id.isin(exposed)
    manifest['fitting_only_component'] = forced
    manifest['oof_fold'] = folds
    manifest['role'] = np.where(forced, 'fitting_only_all_folds', 'evaluate_once_fit_other_four')
    assert manifest.groupby('group_id').oof_fold.nunique().max() == 1
    manifest.to_csv(OUT / 'fold_manifest.csv', index=False)
    table = ROOT / 'data/phase2/phase2_full1798_feature_table.parquet'
    table_stat = (table.stat().st_size, table.stat().st_mtime_ns)
    def read_features(rows):
        data = pd.read_parquet(table, columns=['epic_id'] + features, filters=[('epic_id', 'in', rows.epic_id.tolist())])
        assert data.epic_id.is_unique and set(data.epic_id) == set(rows.epic_id)
        return rows[['epic_id']].merge(data, on='epic_id', validate='one_to_one')[features].astype(float).replace([np.inf, -np.inf], np.nan)
    x = read_features(train)
    scores = np.full((len(train), 3), np.nan)
    diagnostics = []
    for fold in range(5):
        fit = np.flatnonzero(folds != fold)
        hold = np.flatnonzero(folds == fold)
        assert forced[fit].sum() == forced.sum() and not forced[hold].any()
        assert not set(train.group_id.iloc[fit]) & set(train.group_id.iloc[hold])
        counts = np.bincount(y[fit], minlength=3)
        weights = counts.max() / counts
        model = CatBoostClassifier(**params, class_weights=weights.tolist())
        model.fit(x.iloc[fit], y[fit], use_best_model=False)
        assert model.tree_count_ == 599 and list(model.classes_) == [0, 1, 2]
        scores[hold] = model.predict_proba(x.iloc[hold])
        model.save_model(str(OUT / f'fold_{fold}_model.cbm'))
        diagnostics.append({'fold': fold, 'fitting_hosts': len(fit), 'held_hosts': len(hold),
                            'fitting_groups': train.group_id.iloc[fit].nunique(), 'held_groups': train.group_id.iloc[hold].nunique(),
                            'fitting_support': counts.tolist(), 'held_support': np.bincount(y[hold], minlength=3).tolist(),
                            'class_weights': weights.tolist(), 'tree_count': model.tree_count_, 'resolved_parameters': model.get_all_params()})
        dump('fold_diagnostics.json', diagnostics)
        print(f'Fold {fold}: fit={len(fit)}, held={len(hold)}, 599 trees', flush=True)
    assert np.isfinite(scores[eligible]).all() and np.isnan(scores[forced]).all()
    np.testing.assert_allclose(scores[eligible].sum(axis=1), 1, atol=1e-12)
    # Lock threshold before computing any OOF error metrics or loading validation scores/labels.
    threshold, workloads = select_threshold(scores[eligible])
    locked = {'threshold': threshold, 'locked_at_utc': now(), 'selection_label_blind': True,
              'eligible_hosts': len(eligible), 'eligible_groups': train.loc[~forced, 'group_id'].nunique(),
              'excluded_hosts': int(forced.sum()), 'excluded_groups': len(forced_groups), 'directly_exposed_hosts': len(exposed),
              'eligible_support': np.bincount(y[eligible], minlength=3).tolist(),
              'excluded_support': np.bincount(y[forced], minlength=3).tolist(), 'class_order': CLASSES,
              'grid_workloads': workloads}
    dump('selected_threshold.json', locked)
    locked_hash = sha(OUT / 'selected_threshold.json')
    oof = manifest.loc[~forced].copy()
    for k, c in enumerate(CLASSES):
        oof['score__' + c] = scores[eligible, k]
    oof['margin'] = margins(scores[eligible])
    oof['argmax_class'] = np.array(CLASSES)[scores[eligible].argmax(axis=1)]
    oof['locked_outcome'] = np.where(oof.margin >= threshold, oof.argmax_class, 'uncertain_hold')
    oof.to_csv(OUT / 'oof_predictions.csv', index=False)
    curve = []
    for t in GRID:
        result = metrics(y[eligible], scores[eligible].argmax(axis=1), oof.margin.to_numpy(), t)
        curve.append({'threshold': t, **result['counts'], **result['rates']})
    pd.DataFrame(curve).to_csv(OUT / 'oof_tradeoff_curve.csv', index=False)
    val = pd.read_csv(paths[4])
    assert len(val) == 364 and val.epic_id.is_unique and set(val.epic_id) == set(val_rows.epic_id)
    for col in ['group_id', 'model_physical_target']:
        assert val.set_index('epic_id')[col].sort_index().equals(val_rows.set_index('epic_id')[col].sort_index())
    vs = val[['probability__' + c for c in CLASSES]].to_numpy()
    saved = CatBoostClassifier().load_model(str(paths[3]))
    assert saved.tree_count_ == 599 and saved.feature_names_ == features and list(saved.classes_) == [0, 1, 2]
    np.testing.assert_allclose(saved.predict_proba(read_features(val)), vs, atol=1e-14, rtol=0)
    vy = val.model_physical_target.map(dict(zip(CLASSES, range(3)))).to_numpy(dtype=int)
    vp, vm = vs.argmax(axis=1), margins(vs)
    assert np.array_equal(np.array(CLASSES)[vp], val.predicted_class)
    val['margin'] = vm
    val['locked_threshold'] = threshold
    val['accepted'] = vm >= threshold
    val['outcome'] = np.where(val.accepted, val.predicted_class, 'uncertain_hold')
    val.to_csv(OUT / 'validation_outcomes.csv', index=False)
    results = {'no_abstention': metrics(vy, vp, vm, 0), 'locked_rule': metrics(vy, vp, vm, threshold)}
    dump('validation_metrics.json', results)
    intervals = bootstrap(vy, vp, vm, val.group_id.to_numpy(), threshold)
    dump('validation_group_bootstrap_intervals.json', {'method': protocol['intervals'], 'validation_groups': val.group_id.nunique(), 'intervals': intervals})
    rows = []
    for policy, m in results.items():
        for key, value in m['rates'].items():
            num, den = m['rate_denominators'][key]
            rows.append({'policy': policy, 'metric': key, 'numerator': m['counts'][num], 'denominator': m['counts'][den], 'estimate': value, **intervals[policy][key]})
    pd.DataFrame(rows).to_csv(OUT / 'validation_metrics_with_intervals.csv', index=False)
    lines = ['# Baseline v1 selective vetting — exploratory', '',
             f'Locked threshold **t = {threshold:.2f}**: accept argmax when top-two score margin ≥ t; otherwise uncertain_hold. Scores are not asserted calibrated probabilities. Review is an outcome, not a fourth physical class.', '',
             f'Five deterministic stratified group folds: {len(train)} training hosts; {len(eligible)} OOF-evaluated hosts in {locked["eligible_groups"]} groups. {forced.sum()} hosts in {len(forced_groups)} components were fitting-only in all folds, including all 49 historically CNN-exposed hosts. Class order throughout: candidate, EB/variable, noise/artifact. Eligible supports {locked["eligible_support"]}; excluded supports {locked["excluded_support"]}.', '',
             'Exact saved 325 features; v1 learner settings with 599 trees per fold; fitting-label-only balanced weights and fitting-only CatBoost borders. No held-fold fitting, early stopping or learned global preprocessing. Fold models are new experiment artifacts; saved v1 was not refit.', '',
             'Grid 0.00, 0.05, …, 0.95 was saved before fitting. The smallest grid threshold achieving ≥20% OOF review was locked using scores without labels, before error analysis. 20% is a provisional operational benchmark, not a user requirement. No post-error threshold changes.', '',
             '## Training OOF tradeoff (descriptive)', '',
             '| t | Accepted | Review | Accepted error | Candidate contaminants / accepted candidates (EB + noise) | Candidate recovery / ALL candidates | Candidate review |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for r in curve:
        err = r['accepted_error_rate']
        lines.append(f'| {r["threshold"]:.2f} | {r["accepted"]} | {r["review"]} ({r["review_fraction"]:.1%}) | {err:.1%} | {r["candidate_contaminants_total"]}/{r[CLASSES[0]+"__accepted_predictions"]} ({r["candidate_contaminants_eb"]}+{r["candidate_contaminants_noise"]}) | {r[CLASSES[0]+"__accepted_true"]}/{r[CLASSES[0]+"__support"]} | {r[CLASSES[0]+"__review"]} |' if err is not None else f'| {r["threshold"]:.2f} | 0 | {r["review"]} | undefined | undefined | 0/{r[CLASSES[0]+"__support"]} | {r[CLASSES[0]+"__review"]} |')
    lines += ['', '## Validation: all 364 hosts, fixed threshold', '',
              'Saved full_catboost v1 model (599 trees) reproduced its saved validation scores to absolute tolerance 1e-14. Saved scores were used unchanged.', '',
              'Each cell below is numerator/denominator = estimate [95% group-bootstrap interval]. EB denotes the combined EB/variable class. Undefined precision, if any, is not set to zero.', '',
              '| Metric | No abstention | Locked rule |', '|---|---:|---:|']
    for key in results['no_abstention']['rates']:
        cells = []
        for policy, m in results.items():
            a, b = m['rate_denominators'][key]
            v = m['rates'][key]
            ci = intervals[policy][key]
            cells.append(f'{m["counts"][a]}/{m["counts"][b]} = {v:.1%} [{ci["lower"]:.1%}, {ci["upper"]:.1%}]' if v is not None else 'undefined')
        lines.append('| ' + key + ' | ' + ' | '.join(cells) + ' |')
    a, b = results['no_abstention']['counts'], results['locked_rule']['counts']
    lines += ['', 'All candidate-recovery denominators include every one of the 258 true candidates. Deferred hosts are not credited as recovered, and human review is not assumed to fix them.', '',
              f'Locked rule: {b[CLASSES[0]+"__review"]} true candidates sent to review; {b["true_candidates_accepted_as_eb"]} incorrectly accepted as EB and {b["true_candidates_accepted_as_noise"]} as noise. No-abstention values: 0, {a["true_candidates_accepted_as_eb"]}, {a["true_candidates_accepted_as_noise"]}, respectively.', '',
              '## Uncertainty and limits', '',
              f'5000 percentile bootstrap draws sampled all {val.group_id.nunique()} validation groups with replacement, retaining every member and duplicate-group multiplicity. Intervals are pointwise 95%, conditional on fitted v1 and the locked threshold; they do not include model-fitting or threshold-selection uncertainty. Paired locked-minus-baseline rate intervals are saved in validation_group_bootstrap_intervals.json. No independence of hosts within components is assumed.', '',
              'Validation already informed prior model development and model selection, so this is exploratory, not a fresh confirmatory evaluation. Training OOF also inherits historically trained CNN representations; exposed components are excluded from OOF evaluation. Existing campaign/acquisition/label-origin confounding remains. Results do not establish campaign-general performance or a validated operational workload target.', '',
              '## Interpretation', '',
              f'Abstention sends {b["review"]}/364 hosts to review and retains {b["accepted_errors"]} errors among {b["accepted"]} accepted predictions, versus {a["accepted_errors"]}/364 without abstention. It removes {a["accepted_errors"]-b["accepted_errors"]} baseline errors from automatic decisions, while deferring {b["review"]-(a["accepted_errors"]-b["accepted_errors"])} baseline-correct decisions. Candidate contamination changes from {a["candidate_contaminants_total"]}/{a[CLASSES[0]+"__accepted_predictions"]} to {b["candidate_contaminants_total"]}/{b[CLASSES[0]+"__accepted_predictions"]}; automatic candidate recovery changes from {a[CLASSES[0]+"__accepted_true"]}/258 to {b[CLASSES[0]+"__accepted_true"]}/258.', '',
              'No success threshold is inferred from these results. Operational usefulness depends on review capacity and the value placed on lost automatic recovery; review outcomes are unknown. No alternative rule was tuned, policy deployed, full v1 refit performed, or test hosts/predictions accessed. Harmonic and period-ranking investigations remain closed.', '',
              'Artifacts: protocol.json / PROTOCOL.md; fold_manifest.csv (fold −1 is fitting-only); fold_diagnostics.json; fold model files; oof_predictions.csv; oof_tradeoff_curve.csv; selected_threshold.json; validation_outcomes.csv; validation_metrics.json; validation_metrics_with_intervals.csv; validation_group_bootstrap_intervals.json; input_hashes.json; completion.json.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    assert sha(OUT / 'selected_threshold.json') == locked_hash
    assert all(sha(ROOT / p) == h for p, h in hashes.items())
    assert table_stat == (table.stat().st_size, table.stat().st_mtime_ns)
    dump('completion.json', {'completed_at_utc': now(), 'protected_read_artifacts_hashes_unchanged': True,
                             'feature_table_size_mtime_unchanged': True, 'test_accessed': False,
                             'feature_access': 'Parquet column projection and train/validation epic_id filters only; no whole-table hash/read',
                             'threshold_unchanged': True, 'saved_model_scores_verified': True, 'script_sha256': sha(__file__)})
    (OUT / 'experiment_script.py').write_bytes(Path(__file__).read_bytes())
    dump('artifact_hashes.json', {p.name: sha(p) for p in OUT.iterdir() if p.is_file()})
    print(json.dumps({'selected': locked, 'validation': results}), flush=True)


if __name__ == '__main__':
    main()
