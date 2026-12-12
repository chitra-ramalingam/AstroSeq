"""Validation-only integration and synthetic edge cases; temporary review stores."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.Classifiers.K2.Phase2Review import (
    ROOT, BASE, PINS, CLASSES, MODEL_VERSION, POLICY_VERSION,
    ReviewInputError, Phase2ReviewService, apply_policy, digest,
)
from src.Classifiers.K2.Phase2ReviewStore import ReviewStore


class Phase2ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protected = {name: digest(ROOT / name) for name in PINS}
        # No reading of test rows: metadata-only preservation checks for mixed-population files.
        names = ['data/phase2/phase2_full1798_feature_table.parquet',
                 'data/phase2/phase2_feature_generation_manifest.parquet',
                 'docs/phase2/split_freeze_v1/split_manifest.csv',
                 'docs/phase2/phase2_label_inventory.csv']
        cls.file_stats = {n: ((ROOT / n).stat().st_size, (ROOT / n).stat().st_mtime_ns) for n in names}
        cls.service = Phase2ReviewService()
        cls.hosts, cls.rows = cls.service.development()

    @classmethod
    def tearDownClass(cls):
        assert cls.protected == {name: digest(ROOT / name) for name in PINS}
        assert cls.file_stats == {n: ((ROOT / n).stat().st_size, (ROOT / n).stat().st_mtime_ns) for n in cls.file_stats}

    def test_validation_reproduction(self):
        self.assertEqual(len(self.hosts), 364)
        self.assertEqual(self.hosts.policy_outcome.eq('uncertain_hold').sum(), 83)
        self.assertEqual(self.hosts.policy_outcome.ne('uncertain_hold').sum(), 281)
        expected = self.service.saved[['probability__' + c for c in CLASSES]].to_numpy()
        np.testing.assert_allclose(self.hosts[['score__' + c for c in CLASSES]], expected, atol=1e-14, rtol=0)
        self.assertEqual(self.service.model.tree_count_, 599)
        self.assertEqual(list(self.service.model.classes_), [0, 1, 2])

    def test_boundary_class_order_and_ties(self):
        scores = np.array([[.65, .25, .1], [.649, .251, .1], [.25, .65, .1], [.1, .25, .65], [.5, .5, 0]])
        p = apply_policy(scores)
        self.assertEqual(p.margin.iloc[0], .40)
        self.assertEqual(p.policy_outcome.tolist(), [CLASSES[0], 'uncertain_hold', CLASSES[1], CLASSES[2], 'uncertain_hold'])
        self.assertEqual(p.predicted_class.iloc[-1], CLASSES[0])
        for bad in [np.array([[np.nan, 0, 1]]), np.ones((1, 4)), np.array([[.5, .5, .5]])]:
            with self.assertRaises(ReviewInputError):
                apply_policy(bad)

    def test_schema_and_nan_contract(self):
        x = self.rows[self.service.features].iloc[:2].copy()
        x.iloc[0, 0] = np.nan
        self.assertTrue(np.isfinite(self.service.predict(x)[['score__' + c for c in CLASSES]]).all().all())
        self.assertTrue(pd.isna(x.iloc[0, 0]))
        infinite = x.copy()
        infinite.iloc[0, 0] = np.inf
        np.testing.assert_allclose(self.service.predict(x)[['score__' + c for c in CLASSES]],
                                   self.service.predict(infinite)[['score__' + c for c in CLASSES]], atol=0, rtol=0)
        text = x.copy()
        text[text.columns[0]] = 'invalid'
        for invalid in [x.iloc[:, :-1], x.iloc[:, ::-1], x.assign(extra=1), text, x.iloc[:0]]:
            with self.assertRaises(ReviewInputError):
                self.service.predict(invalid)

    def test_identity_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / BASE / 'full_catboost/model.cbm'
            model.parent.mkdir(parents=True)
            model.write_bytes(b'not the frozen model')
            with self.assertRaisesRegex(ReviewInputError, 'identity mismatch'):
                Phase2ReviewService(tmp)

    def payload(self, epic):
        return dict(submission_id='fixture-1', epic=epic, run_id=self.service.run_id,
                    model_version=MODEL_VERSION, model_id=self.service.model_id,
                    policy_version=POLICY_VERSION, policy_id=self.service.policy_id,
                    assessment='unresolved', notes='Synthetic test only', evidence_references='fixture:fold-P',
                    reviewer='test-fixture', expected_previous=None)

    def test_store_restart_history_idempotency_and_append_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'reviews.sqlite3'
            store = ReviewStore(path)
            payload = self.payload(self.hosts.epic_id.iloc[0])
            first = store.append(**payload)
            self.assertEqual(store.append(**payload), first)
            reopened = ReviewStore(path)
            self.assertEqual(len(reopened.history(payload['epic'], payload['run_id'])), 1)
            second = dict(payload, submission_id='fixture-2', assessment='candidate-like', expected_previous=first)
            reopened.append(**second)
            history = reopened.history(payload['epic'], payload['run_id'])
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]['previous_id'], first)
            self.assertTrue(history[0]['created_utc'].endswith('+00:00'))
            with self.assertRaisesRegex(ValueError, 'another session'):
                reopened.append(**dict(payload, submission_id='stale'))
            with self.assertRaisesRegex(ValueError, 'different assessment'):
                reopened.append(**dict(payload, notes='changed'))
            with closing(reopened.connect()) as db:
                for sql in ['UPDATE assessments SET notes="overwrite"', 'DELETE FROM assessments']:
                    with self.assertRaises(sqlite3.IntegrityError):
                        db.execute(sql)

    def test_evidence_reads_existing_validation_only(self):
        epic = self.hosts.epic_id.iloc[0]
        evidence = self.service.evidence(epic, self.rows.loc[epic])
        self.assertGreater(len(evidence['curves']), 0, evidence['messages'])
        self.assertEqual([f['label'] for f in evidence['folds']], ['P/2', 'P', '2P'])
        for f, prefix in zip(evidence['folds'], ['p_half', 'p', '2p']):
            self.assertEqual(f['period'], self.rows.loc[epic, prefix + '_period_days'])
        with self.assertRaises(ReviewInputError):
            self.service.evidence('EPIC_SYNTHETIC_NOT_ALLOWED', self.rows.iloc[0])
        row = self.rows.loc[epic].copy()
        row['period_search_mode'] = 'catalogue'
        unavailable = self.service.evidence(epic, row)
        self.assertEqual(unavailable['folds'], [])
        with patch('pandas.read_parquet', side_effect=FileNotFoundError('synthetic missing evidence')):
            missing = self.service.evidence(epic, row)
        self.assertTrue(any('unavailable' in m.lower() for m in missing['messages']))

    def test_streamlit_save_reopen_filters_and_history(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ASTROSEQ_REVIEW_DB': str(Path(tmp) / 'ui.sqlite3')}):
            app = AppTest.from_file(str(ROOT / 'phase2_review_app.py'), default_timeout=90).run()
            self.assertEqual(len(app.exception), 0)
            epic = self.hosts.epic_id.iloc[0]
            app.text_input(key='search').set_value(epic).run()
            self.assertEqual(app.selectbox(key='host').value, epic)
            self.assertEqual(len(app.get('plotly_chart')), 2)  # Time domain and selected saved fold.
            app.text_input(key='reviewer').set_value('synthetic-ui-reviewer')
            app.text_area(key='notes').set_value('Temporary UI test assessment')
            app.text_area(key='references').set_value('Saved P fold')
            app.radio(key=f'fold_{epic}').set_value('P').run()
            self.assertEqual(app.text_area(key='notes').value, 'Temporary UI test assessment')
            self.assertEqual(app.text_area(key='references').value, 'Saved P fold')
            app.button(key='save_assessment').click().run()
            self.assertEqual(len(app.exception), 0)
            app.run()  # Ordinary UI rerun must not create another record.
            store = ReviewStore(Path(tmp) / 'ui.sqlite3')
            self.assertEqual(len(store.history(epic, self.service.run_id)), 1)
            reopened = AppTest.from_file(str(ROOT / 'phase2_review_app.py'), default_timeout=90).run()
            reopened.selectbox(key='completion_filter').select('Assessment recorded').run()
            self.assertEqual(reopened.selectbox(key='host').options, [epic])
            self.assertTrue(any('synthetic-ui-reviewer' in m.value for m in reopened.markdown))
            reopened.text_input(key='reviewer').set_value('synthetic-ui-reviewer')
            reopened.selectbox(key='assessment').select('candidate-like')
            reopened.button(key='save_assessment').click().run()
            self.assertEqual(len(store.history(epic, self.service.run_id)), 2)
            reopened.selectbox(key='completion_filter').select('All').run()
            reopened.selectbox(key='policy_filter').select('uncertain_hold').run()
            self.assertEqual(len(reopened.selectbox(key='host').options), 83)
            reopened.selectbox(key='policy_filter').select('All').run()
            self.assertEqual(len(reopened.selectbox(key='host').options), 364)
            reopened.selectbox(key='class_filter').select(CLASSES[2]).run()
            self.assertEqual(len(reopened.selectbox(key='host').options), 28)
            self.assertEqual(len(reopened.exception), 0)

    def test_unreviewed_filter_excludes_open_reviewed_host_without_losing_draft(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ASTROSEQ_REVIEW_DB': str(Path(tmp) / 'filter.sqlite3')}):
            first = self.hosts.epic_id.iloc[0]
            app = AppTest.from_file(str(ROOT / 'phase2_review_app.py'), default_timeout=90).run()
            app.text_input(key='reviewer').set_value('synthetic-filter-reviewer')
            app.text_area(key='notes').set_value('Saved synthetic note')
            app.button(key='save_assessment').click().run()
            store = ReviewStore(Path(tmp) / 'filter.sqlite3')
            self.assertEqual(len(store.history(first, self.service.run_id)), 1)

            reopened = AppTest.from_file(str(ROOT / 'phase2_review_app.py'), default_timeout=90).run()
            self.assertEqual(reopened.selectbox(key='host').value, first)
            reopened.selectbox(key='completion_filter').select('Not yet reviewed').run()
            self.assertNotIn(first, reopened.selectbox(key='host').options)
            self.assertNotEqual(reopened.selectbox(key='host').value, first)
            self.assertEqual(len(reopened.selectbox(key='host').options), 363)
            self.assertEqual(len(store.history(first, self.service.run_id)), 1)

            reopened.selectbox(key='completion_filter').select('All').run()
            reopened.selectbox(key='host').select(first).run()
            reopened.text_area(key='notes').set_value('Unsaved synthetic revision').run()
            reopened.selectbox(key='completion_filter').select('Not yet reviewed').run()
            self.assertEqual(reopened.session_state['active_epic'], first)
            self.assertIsNone(reopened.selectbox(key='host').value)
            self.assertNotIn(first, reopened.selectbox(key='host').options)
            self.assertEqual(reopened.text_area(key='notes').value, 'Unsaved synthetic revision')
            self.assertEqual(len(store.history(first, self.service.run_id)), 1)
            self.assertEqual(len(reopened.exception), 0)

    def test_review_navigation_drafts_skip_and_save_next(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ASTROSEQ_REVIEW_DB': str(Path(tmp) / 'queue.sqlite3')}):
            app = AppTest.from_file(str(ROOT / 'phase2_review_app.py'), default_timeout=90).run()
            first, second, third = self.hosts.epic_id.iloc[:3]
            store = ReviewStore(Path(tmp) / 'queue.sqlite3')
            self.assertEqual(app.selectbox(key='host').value, first)
            app.text_area(key='notes').set_value('Unsaved synthetic note').run()
            app.radio(key=f'fold_{first}').set_value('2P').run()
            self.assertEqual(app.text_area(key='notes').value, 'Unsaved synthetic note')
            app.selectbox(key='host').select(second).run()
            self.assertEqual(app.selectbox(key='host').value, first)
            self.assertEqual(app.session_state['active_epic'], first)
            self.assertTrue(any('Discard that draft' in m.value for m in app.warning))
            self.assertEqual(app.session_state['drafts'][first]['notes'], 'Unsaved synthetic note')
            self.assertEqual(app.text_area(key='notes').value, 'Unsaved synthetic note')
            app.button(key='stay_here').click().run()
            self.assertEqual(app.text_area(key='notes').value, 'Unsaved synthetic note')
            app.button(key='skip_now').click().run()
            self.assertEqual(app.session_state['active_epic'], second)
            self.assertEqual(store.history(first, self.service.run_id), [])
            app.text_input(key='reviewer').set_value('synthetic-queue-reviewer')
            app.text_area(key='notes').set_value('Synthetic second-host assessment')
            app.button(key='save_next').click().run()
            self.assertEqual(app.session_state['active_epic'], third)
            self.assertEqual(store.history(first, self.service.run_id), [])
            saved = store.history(second, self.service.run_id)
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]['notes'], 'Synthetic second-host assessment')
            app.run()
            self.assertEqual(len(store.history(second, self.service.run_id)), 1)
            app.selectbox(key='host').select(second).run()
            self.assertEqual(app.session_state['active_epic'], second)
            self.assertTrue(any('Assessment recorded' in m.value for m in app.markdown))
            reopened = AppTest.from_file(str(ROOT / 'phase2_review_app.py'), default_timeout=90).run()
            reopened.selectbox(key='host').select(second).run()
            self.assertTrue(any('Synthetic second-host assessment' in m.value for m in reopened.text))
            self.assertEqual(len(reopened.exception), 0)


if __name__ == '__main__':
    unittest.main()
