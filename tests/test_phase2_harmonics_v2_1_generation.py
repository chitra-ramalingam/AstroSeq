"""Orchestration checks only; never open validation/test light curves."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts import generate_phase2_harmonics_v2_1_frozen as gen


class GenerationTests(unittest.TestCase):
    def host(self):
        return dict(epic_id='TRAIN_DEMO',group_id='shared',partition='train',
                    periods={'p_half':1.,'p':2.,'2p':4.},inputs=[dict(path=gen.canonical('allowed.fits'),sha256='hash')],
                    input_manifest_reason='',input_identity_sha256='input',contract_sha256='contract')

    def test_projection_does_not_return_forbidden_fields_or_excluded_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'manifest.csv'
            p.write_text('epic_id,partition,group_id,forbidden\nA,train,G,secret1\nB,validation,H,secret2\nC,test,J,secret3\n')
            got=gen.csv_projection(p,['epic_id','partition','group_id'],'partition',{'train','validation'})
        self.assertEqual(got,[dict(epic_id='A',partition='train',group_id='G'),dict(epic_id='B',partition='validation',group_id='H')])

    def test_reuse_requires_exact_period_group_and_source_identity(self):
        h=self.host();rows=pd.DataFrame([dict(epic_id=h['epic_id'],period_role=r,period_days=p) for r,p in h['periods'].items()])
        sources={h['epic_id']:dict(group_id=h['group_id'],inputs=h['inputs'])}
        with patch.object(gen,'OLD_ROWS',rows,create=True),patch.object(gen,'OLD_SOURCES',sources,create=True):
            self.assertTrue(gen.can_reuse(h))
            altered=dict(h,partition='validation');self.assertFalse(gen.can_reuse(altered))
            altered=dict(h,group_id='other');self.assertFalse(gen.can_reuse(altered))
            altered=dict(h,inputs=[dict(path=h['inputs'][0]['path'],sha256='different')]);self.assertFalse(gen.can_reuse(altered))
            altered=dict(h,periods={**h['periods'],'p':np.nextafter(2.,3.)});self.assertFalse(gen.can_reuse(altered))

    def test_failures_retain_three_roles_and_all_draw_placeholders(self):
        rows,draws,_=gen.failure_rows(self.host(),'runtime_failure','example',['primary_depth','primary_geometry_unstable'],['held_depth'])
        self.assertEqual(len(rows),3);self.assertEqual(len(draws),72)
        self.assertTrue(rows.primary_depth.isna().all());self.assertTrue(rows.primary_geometry_unstable.isna().all())
        self.assertTrue(draws.held_depth.isna().all());self.assertTrue(draws.reason.eq('runtime_failure:example').all())
        self.assertEqual(set(rows.period_days),{1.,2.,4.})

    def test_coverage_is_supplemental_and_does_not_mutate_draws(self):
        draws=pd.DataFrame([dict(repeat=0,fold=0,event=e,center_phase=c,width_days=.081736,detected=True,reason='',fit_blocks='[0, 1]',excluded_blocks='[2, 3]') for e,c in [('primary',.2),('secondary',.7)]])
        before=draws.copy(deep=True);t=np.arange(0,32,.020434);y=np.zeros(len(t))
        coverage=gen.supplemental_coverage(t,y,2.,'shared',draws)
        pd.testing.assert_frame_equal(draws,before)
        self.assertEqual(len(coverage),4);self.assertTrue(coverage.coverage.notna().all())
        self.assertEqual(set(coverage.subset),{'fit','held'})

    def test_exact_assessment_integrity(self):
        self.assertTrue(gen.verify_assessment()['replay_identical'])
        self.assertEqual(gen.sha(gen.ASSESSED/'protocol.json'),gen.PROTOCOL_SHA)

    def test_checkpoint_cannot_reuse_different_inputs(self):
        h=self.host()
        with tempfile.TemporaryDirectory() as directory,patch.object(gen,'OUT',Path(directory)):
            folder=Path(directory)/'checkpoints'/'train'/h['epic_id'];folder.mkdir(parents=True)
            gen.dump(folder/'complete.json',dict(contract_sha256='contract',input_identity_sha256='wrong',files_sha256={}))
            with self.assertRaises(AssertionError):gen.valid_checkpoint(h)

    def test_worker_persists_completed_rows_and_coverage(self):
        oldrows=pd.read_parquet(gen.ASSESSED/'training_measurements.parquet')
        olddraws=pd.read_parquet(gen.ASSESSED/'training_geometry_draws.parquet')
        with tempfile.TemporaryDirectory() as directory,patch.object(gen,'OUT',Path(directory)):
            source=Path(directory)/'source.fits';source.write_bytes(b'synthetic input placeholder')
            h=self.host();h['inputs']=[dict(path=str(source),sha256=gen.sha(source))]
            t=np.arange(0,48,.020434);y=np.zeros(len(t))
            with patch.object(gen,'ACTIVE_FREEZE','contract',create=True),patch.object(gen,'OLD_ROWS',oldrows,create=True),patch.object(gen,'OLD_DRAWS',olddraws,create=True),patch.object(gen,'can_reuse',return_value=False),patch.object(gen,'load_training_lc',return_value=(t,y,[])):
                result=gen.generate_host(h)
            self.assertEqual(result['statuses'],{'completed':3})
            self.assertTrue(gen.valid_checkpoint(h))
            folder=Path(directory)/'checkpoints'/'train'/h['epic_id']
            rows=pd.read_parquet(folder/'measurements.parquet');cov=pd.read_parquet(folder/'coverage.parquet')
            self.assertEqual(len(rows),3);self.assertEqual(len(cov),144)
            self.assertTrue(rows.primary_depth.isna().all())

    def test_input_failure_is_not_scientific_abstention(self):
        oldrows=pd.read_parquet(gen.ASSESSED/'training_measurements.parquet')
        olddraws=pd.read_parquet(gen.ASSESSED/'training_geometry_draws.parquet')
        with tempfile.TemporaryDirectory() as directory,patch.object(gen,'OUT',Path(directory)),patch.object(gen,'ACTIVE_FREEZE','contract',create=True),patch.object(gen,'OLD_ROWS',oldrows,create=True),patch.object(gen,'OLD_DRAWS',olddraws,create=True):
            h=self.host();h['input_manifest_reason']='missing_source_manifest'
            result=gen.generate_host(h)
            self.assertEqual(result['statuses'],{'input_failure':3})
            self.assertTrue(gen.valid_checkpoint(h))


if __name__=='__main__':unittest.main()
