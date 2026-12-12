import hashlib
import json
import unittest
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from src.Classifiers.K2.ExperimentalV2.harmonic_measurements import Config,circular_delta
from src.Classifiers.K2.ExperimentalV2.crossfit import assignments,geometry_draw,measure_crossfit


class CrossfitTests(unittest.TestCase):
    cfg=replace(Config(),phase_bins=1024,bootstrap_replicates=64)

    def signal(self,span=160):
        t=np.arange(0,span,.020434)
        y=np.random.default_rng(7301).normal(0,.0002,len(t))
        y[abs(circular_delta(t/2.31,.999))*2.31<.081736/2]-=.01
        return t,y

    def test_every_draw_excluded_flux_cannot_select_geometry(self):
        t,y=self.signal()
        blocks=np.floor(t/8).astype(int)
        keys=['event','detected','center_phase','width_days','width_at_grid_edge','fit_blocks','n_fit_event_blocks']
        for repeat in range(self.cfg.crossfit_repeats):
            for fold in range(3):
                a=geometry_draw(t,y,2.31,'same',repeat,fold,self.cfg)
                altered=y.copy();mask=assignments(blocks,'same',repeat,self.cfg)==fold
                altered[mask]=np.random.default_rng(42).normal(0,20,mask.sum())
                altered[np.flatnonzero(mask)[::2]]=np.nan
                b=geometry_draw(t,altered,2.31,'same',repeat,fold,self.cfg)
                pd.testing.assert_frame_equal(pd.DataFrame(a)[keys],pd.DataFrame(b)[keys])
                for row in a:
                    self.assertFalse(set(json.loads(row['fit_blocks']))&set(json.loads(row['excluded_blocks'])))
                    self.assertTrue(set(json.loads(row['held_blocks']))<=set(json.loads(row['excluded_blocks'])))

    def test_identical_reruns_outputs_and_hashes(self):
        t,y=self.signal()
        a,da=measure_crossfit(t,y,2.31,'same',self.cfg)
        b,db=measure_crossfit(t[::-1],y[::-1],2.31,'same',self.cfg)
        sa=pd.DataFrame([a]).to_csv(index=False)+da.to_csv(index=False)
        sb=pd.DataFrame([b]).to_csv(index=False)+db.to_csv(index=False)
        self.assertEqual(sa,sb)
        self.assertEqual(hashlib.sha256(sa.encode()).hexdigest(),hashlib.sha256(sb.encode()).hexdigest())
        self.assertEqual(a['period_days'],2.31)

    def test_group_assignment_independent_of_host_period_and_available_blocks(self):
        blocks=np.arange(-5,30)
        for repeat in range(4):
            full=assignments(blocks,'same',repeat,self.cfg)
            np.testing.assert_equal(full[::2],assignments(blocks[::2],'same',repeat,self.cfg))
            np.testing.assert_equal(full,assignments(blocks,'same',repeat,self.cfg))

    def test_sparse_missing_support_is_nan(self):
        t,y=self.signal(16)
        r,d=measure_crossfit(t,y,31.7,'same',self.cfg)
        for event in ['primary','secondary']:
            self.assertTrue(r[event+'_insufficient_independent_support'])
            self.assertTrue(np.isnan(r[event+'_depth']))
            self.assertTrue(np.isnan(r[event+'_interval_low']))
        self.assertFalse(d.usable.any())
        self.assertTrue(d.held_depth.isna().all())
        self.assertTrue(d.reason.ne('').all())

    def test_no_fallback_geometry_in_crossfit(self):
        t=np.arange(0,80,.02)
        r,d=measure_crossfit(t,np.zeros(len(t)),2.31,'same',self.cfg)
        self.assertTrue(d.center_phase.isna().all());self.assertTrue(d.width_days.isna().all())
        self.assertEqual(r['secondary_status'],'abstained')

    def test_missing_parity_remains_nan(self):
        t,y=self.signal();keep=np.floor(t/2.31-.999+.5).astype(int)%2==0
        _,d=measure_crossfit(t[keep],y[keep],2.31,'same',self.cfg)
        primary=d[d.event.eq('primary')&d.detected]
        self.assertTrue(primary.odd_depth.isna().all())

    def test_precommitted_protocol_and_configuration(self):
        from scripts.evaluate_phase2_crossfit_v2 import verify
        verify()

    def test_training_replay_cannot_call_population_selection(self):
        import ast
        path=Path(__file__).resolve().parents[1]/'scripts/evaluate_phase2_crossfit_v2.py'
        tree=ast.parse(path.read_text())
        calls={n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
        self.assertFalse(calls&{'training_assignments','select_training','measure_harmonic'})

    def test_v1_and_frozen_write_attempts_rejected_before_io(self):
        # Emit audit events only: this test never opens or alters protected files.
        code="""
import sys
from scripts.evaluate_phase2_crossfit_v2 import restrict_writes, ROOT
restrict_writes()
for name in ['docs/phase2/split_freeze_v1/split_manifest.csv', 'scripts/prepare_gatevetter_v0_2_deep_review.py']:
    try:
        sys.audit('open', str(ROOT/name), 'w', 512)
    except PermissionError:
        continue
    raise AssertionError('protected write accepted')
"""
        result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
