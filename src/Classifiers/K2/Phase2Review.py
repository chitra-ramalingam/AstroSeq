"""Read-only baseline v1 adapter and validation-only research evidence access."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype, is_complex_dtype
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[3]
BASE = 'experiments/phase2/baseline_v1'
SELECTIVE = 'experiments/phase2/selective_vetting_v1_20260919'
CLASSES = ('candidate_like', 'false_positive_eb_or_variable', 'reject_as_noise_or_artifact')
LABELS = dict(zip(CLASSES, ('Candidate-like', 'EB/variable', 'Noise/artifact')))
MODEL_VERSION = 'baseline_v1/full_catboost'
POLICY_VERSION = 'selective_vetting_v1_20260919/margin_0.40'
PINS = {
    f'{BASE}/full_catboost/model.cbm': '9b93860fa22f88a5bd2437d191d9bc94f553a26fbe0625407478f42577efe196',
    f'{BASE}/full_catboost/features.json': 'da8527401abceffb000e9f41b4fe254a1e8154d0142338c288af78d9070c2a09',
    f'{BASE}/full_catboost/validation_predictions.csv': 'c1408f19667ab434cb998077e7fed6fd4cb8f8c430c5bf5bb2663aaf60b11862',
    f'{BASE}/configuration.json': 'eacaeef152a1e460cc5ac5c98b073ba4ef2fadf55ea9e2f35d0e9b7f68469761',
    f'{SELECTIVE}/selected_threshold.json': 'a87e225df873db44a3b77ab7caf3f56773f0e698bae429b450704f24479ed990',
    'docs/phase2/split_freeze_v1/feature_policy.json': 'ee34e11bd7cb8b86315d311bed32ce1ad6c1ca8a6531ebcd8c224390cde4dd7a',
}


class ReviewInputError(ValueError):
    """Artifact/schema mismatch: no substitute predictions may be produced."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_policy(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != 3 or not np.isfinite(scores).all():
        raise ReviewInputError('Expected finite scores in the original three-class order.')
    if (scores < 0).any() or (scores > 1).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-12, rtol=0):
        raise ReviewInputError('Invalid v1 class score vectors.')
    ordered = np.sort(scores, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    prediction = np.array(CLASSES)[scores.argmax(axis=1)]
    return pd.DataFrame({'predicted_class': prediction, 'margin': margin,
                         'policy_outcome': np.where(margin < .40, 'uncertain_hold', prediction)})


class Phase2ReviewService:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        for name, expected in PINS.items():
            path = self.root / name
            if not path.is_file() or digest(path) != expected:
                raise ReviewInputError(f'Frozen artifact identity mismatch or missing file: {name}')
        self.features = json.loads((self.root / BASE / 'full_catboost/features.json').read_text())
        config = json.loads((self.root / BASE / 'configuration.json').read_text())
        policy = json.loads((self.root / 'docs/phase2/split_freeze_v1/feature_policy.json').read_text())
        threshold = json.loads((self.root / SELECTIVE / 'selected_threshold.json').read_text())
        expected_features = [f for f in policy['primary_allowlist'] if f not in {'cnn_probability', 'missing__cnn_probability'}] + ['cnn_probability'] + policy['optional_embedding_allowlist']
        if self.features != expected_features or len(self.features) != 325 or len(set(self.features)) != 325:
            raise ReviewInputError('Frozen 325-feature policy/order mismatch.')
        if config['class_mapping'] != dict(zip(CLASSES, range(3))) or threshold['threshold'] != .4:
            raise ReviewInputError('Class mapping or fixed policy mismatch.')
        self.model = CatBoostClassifier().load_model(str(self.root / BASE / 'full_catboost/model.cbm'))
        if self.model.tree_count_ != 599 or self.model.feature_names_ != self.features or list(self.model.classes_) != [0, 1, 2]:
            raise ReviewInputError('Model trees, class order or feature order mismatch.')
        self.model_id = PINS[f'{BASE}/full_catboost/model.cbm']
        self.policy_id = PINS[f'{SELECTIVE}/selected_threshold.json']
        self.run_id = 'validation_v1:' + PINS[f'{BASE}/full_catboost/validation_predictions.csv']
        self.saved = pd.read_csv(self.root / BASE / 'full_catboost/validation_predictions.csv')
        if len(self.saved) != 364 or not self.saved.epic_id.is_unique:
            raise ReviewInputError('Expected exactly 364 unique validation examples.')
        self.allowed_hosts = frozenset(self.saved.epic_id)

    def predict(self, frame):
        if not isinstance(frame, pd.DataFrame) or frame.empty or list(frame.columns) != self.features:
            raise ReviewInputError('Input must contain exactly the 325 required columns in saved order; no missing, extra or duplicate columns.')
        invalid = [c for c in self.features if not (is_numeric_dtype(frame[c]) or is_bool_dtype(frame[c])) or is_complex_dtype(frame[c])]
        if invalid:
            raise ReviewInputError(f'Non-numeric feature columns: {invalid}')
        # Exact v1 preprocessing. NaNs remain; infinities become NaN in memory only.
        x = frame.astype('float64').replace([np.inf, -np.inf], np.nan)
        scores = self.model.predict_proba(x)
        output = apply_policy(scores)
        for i, name in enumerate(CLASSES):
            output['score__' + name] = scores[:, i]
        return output

    def development(self):
        columns = ['epic_id', 'campaign', 'period_search_mode'] + self.features
        try:
            rows = pd.read_parquet(self.root / 'data/phase2/phase2_full1798_feature_table.parquet',
                                   columns=columns, filters=[('epic_id', 'in', sorted(self.allowed_hosts))])
        except Exception as exc:
            raise ReviewInputError(f'Cannot read required validation feature schema: {exc}') from exc
        if not rows.epic_id.is_unique or set(rows.epic_id) != self.allowed_hosts:
            raise ReviewInputError('Validation feature rows are missing or duplicated.')
        rows = self.saved[['epic_id']].merge(rows, on='epic_id', validate='one_to_one')
        output = self.predict(rows[self.features])
        expected = self.saved[['probability__' + c for c in CLASSES]].to_numpy()
        if not np.allclose(output[['score__' + c for c in CLASSES]], expected, atol=1e-14, rtol=0):
            raise ReviewInputError('Validation inference does not reproduce saved v1 scores (absolute tolerance 1e-14).')
        if not output.predicted_class.equals(self.saved.predicted_class):
            raise ReviewInputError('Saved validation class order mismatch.')
        if output.policy_outcome.eq('uncertain_hold').sum() != 83:
            raise ReviewInputError('Saved policy does not reproduce 83 validation review outcomes.')
        output.insert(0, 'epic_id', rows.epic_id)
        output['campaign'] = rows.campaign
        return output, rows.set_index('epic_id')

    def evidence(self, epic, row):
        if epic not in self.allowed_hosts:
            raise ReviewInputError('Only the existing validation development examples are supported.')
        # Read only this allowed host. Never search directories or query acquisition APIs.
        result = {'sources': [], 'messages': [], 'curves': [], 'folds': []}
        try:
            manifest = pd.read_parquet(self.root / 'data/phase2/phase2_feature_generation_manifest.parquet',
                                      columns=['epic_id', 'local_light_curve_path'], filters=[('epic_id', '==', epic)])
            if len(manifest) != 1:
                raise ReviewInputError('No unique saved local light-curve manifest entry.')
            paths = json.loads(manifest.iloc[0].local_light_curve_path)
            if not isinstance(paths, list) or not paths:
                raise ReviewInputError('No saved local light-curve path.')
            # Reuse the existing FITS reader, cadence preprocessing and plot helpers only.
            # No event/period search or feature generation functions are called.
            from scripts.generate_phase2_local949_features import fits_time_flux, normalize_to_long_cadence
            from scripts.build_manual_vetting_next64_plot_pack import phase_centered, phase_bin_median
            from src.Classifiers.K2.Systematics.K2_SNR import K2SNR
            for name in paths:
                path = Path(name)
                path = (self.root / path).resolve() if not path.is_absolute() else path.resolve()
                if not path.is_relative_to(self.root.resolve()) or epic.removeprefix('EPIC_') not in path.name:
                    result['messages'].append('Saved evidence path is outside this checkout or does not match the EPIC; unavailable.')
                    continue
                if not path.is_file():
                    result['messages'].append(f'Local light curve unavailable: {path.name}')
                    continue
                t, f = fits_time_flux(path, quality_zero_only=True)
                t, f = normalize_to_long_cadence(t, f)
                resid = np.asarray(K2SNR().normalize(time=t, flux=f)['resid'])
                result['curves'].append(pd.DataFrame({'time': t, 'flux': f, 'residual': resid}))
                result['sources'].append(str(path.relative_to(self.root.resolve())))
            if not result['curves']:
                result['messages'].append('Time-domain and folded evidence unavailable: no readable local light curve.')
                return result
            if row.get('period_search_mode') != 'label_blind_v1':
                result['messages'].append('Saved label-blind period provenance unavailable; folds are unavailable.')
                return result
            lc = pd.concat(result['curves'], ignore_index=True)
            for label, prefix in [('P/2', 'p_half'), ('P', 'p'), ('2P', '2p')]:
                period, center = row.get(prefix + '_period_days'), row.get(prefix + '_cluster_center_phase')
                if not np.isfinite(period) or period <= 0 or not np.isfinite(center):
                    result['messages'].append(f'{label} fold unavailable: saved period or phase center is missing.')
                    continue
                phase = phase_centered(lc.time.to_numpy(), period, center)
                result['folds'].append({'label': label, 'period': float(period),
                                        'points': pd.DataFrame({'phase': phase, 'residual': lc.residual}),
                                        'bins': phase_bin_median(phase, lc.residual.to_numpy(), bins=140)})
        except Exception as exc:
            result['messages'].append(f'Evidence unavailable: {exc}')
        return result
