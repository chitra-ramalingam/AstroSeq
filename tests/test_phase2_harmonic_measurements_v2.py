import unittest
import tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from src.Classifiers.K2.ExperimentalV2.harmonic_measurements import (
    Config, block_partition, circular_delta, measure_harmonic, epoch_measurements,
    summary, secondary_status, block_weights)


class HarmonicMeasurementTests(unittest.TestCase):
    cfg=replace(Config(),phase_bins=1024,bootstrap_replicates=128)

    def signal(self,period=2.31,phase=.99,width=.081736,secondary=None):
        t=np.arange(0,240,.010217)
        y=np.random.default_rng(81).normal(0,.00015,len(t))
        y[np.abs(circular_delta(t/period,phase))*period<width/2]-=.01
        if secondary is not None:
            ph,depth=secondary
            y[np.abs(circular_delta(t/period,ph))*period<width/2]-=depth
        return t,y

    def test_narrow_and_phase_boundary(self):
        t,y=self.signal()
        r,_=measure_harmonic(t,y,2.31,'groupA',old_center=.02,cfg=self.cfg)
        self.assertTrue(r['primary_fit_supported'])
        self.assertLess(abs(circular_delta(r['primary_center_phase'],.99)),.02)
        self.assertLess(abs(r['primary_width_days']-.081736),.04)
        self.assertGreater(r['held_primary_depth'],.008)
        self.assertLess(r['primary_center_offset_phase'],0)

    def test_held_flux_cannot_change_fit(self):
        t,y=self.signal()
        _,held,_=block_partition(t,'groupA',self.cfg)
        a,_=measure_harmonic(t,y,2.31,'groupA',cfg=self.cfg)
        altered=y.copy();altered[held]+=np.random.default_rng(3).normal(0,2,held.sum())
        b,_=measure_harmonic(t,altered,2.31,'groupA',cfg=self.cfg)
        for key in ['primary_center_phase','primary_width_days','secondary_center_phase','secondary_width_days']:
            self.assertEqual(a[key],b[key])

    def test_input_order_and_old_center_not_used_to_fit(self):
        t,y=self.signal()
        a,_=measure_harmonic(t,y,2.31,'groupA',old_center=.01,cfg=self.cfg)
        b,_=measure_harmonic(t[::-1],y[::-1],2.31,'groupA',old_center=.6,cfg=self.cfg)
        for k in ['primary_center_phase','primary_width_days','held_primary_depth','held_primary_ci_low']:
            self.assertEqual(a[k],b[k])

    def test_invalid_period_and_empty_data(self):
        r,e=measure_harmonic([],[],np.nan,'x',cfg=self.cfg)
        self.assertEqual(r['failure_reason'],'invalid_period')
        self.assertTrue(e.empty)
        with self.assertRaises(ValueError): measure_harmonic([1],[1,2],1,'x')

    def test_no_signal_fallback_is_explicit(self):
        t=np.arange(0,80,.02)
        r,_=measure_harmonic(t,np.zeros(len(t)),2,'g',cfg=self.cfg)
        self.assertEqual(r['status'],'fallback_only')
        self.assertTrue(r['primary_fallback_used'])
        self.assertTrue(np.isnan(r['primary_fitted_width_days']))
        self.assertEqual(r['secondary_status'],'unsupported_fit')

    def test_long_period_with_no_predicted_epoch(self):
        t=np.arange(1,1.9,.02)
        r,e=measure_harmonic(t,np.zeros(len(t)),80,'g',cfg=self.cfg)
        self.assertEqual(r['status'],'fallback_only')
        self.assertEqual(r['fit_primary_n_epochs'],0)
        self.assertTrue(np.isnan(r['held_primary_depth']))

    def test_shared_group_partition_and_bootstrap(self):
        t=np.arange(0,80,.1)
        a=block_partition(t,'same',self.cfg)
        b=block_partition(t+1e-9,'same',self.cfg)
        np.testing.assert_equal(a[1],b[1])
        wa=block_weights(np.array([1,2,3]),'same',self.cfg)
        wb=block_weights(np.array([3,1]),'same',self.cfg)
        np.testing.assert_equal(wa[:,2],wb[:,0]);np.testing.assert_equal(wa[:,0],wb[:,1])

    def test_duplicate_timestamps_do_not_inflate_support(self):
        t,y=self.signal()
        a,_=measure_harmonic(t,y,2.31,'g',cfg=self.cfg)
        b,_=measure_harmonic(np.tile(t,2),np.tile(y,2),2.31,'g',cfg=self.cfg)
        for key in ['input_cadences','fit_primary_n_cadences','primary_center_phase','held_primary_uncertainty']:
            self.assertEqual(a[key],b[key])

    def test_bad_configuration_rejected(self):
        with self.assertRaises(ValueError):replace(self.cfg,guard_days=.01)
        with self.assertRaises(ValueError):replace(self.cfg,min_uncertainty_blocks=2)
        with self.assertRaises(ValueError):replace(self.cfg,crossfit_repeats=0)

    def test_short_cadence_preprocessing_does_not_mix_blocks(self):
        from astropy.io import fits
        from scripts.prototype_phase2_harmonics_v2 import load_training_lc, CFG
        t=np.arange(.003,40,.005)
        y=1+.001*np.sin(t)
        _,held,_=block_partition(t,'preprocessing_group',CFG)
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for i,flux in enumerate([y,y+held.astype(float)*.5]):
                path=Path(directory)/f'input_{i}.fits'
                fits.HDUList([fits.PrimaryHDU(),fits.BinTableHDU.from_columns([
                    fits.Column(name='TIME',format='D',array=t),fits.Column(name='FLUX',format='D',array=flux),
                    fits.Column(name='QUALITY',format='J',array=np.zeros(len(t),int))])]).writeto(path)
                paths.append(path)
            ta,ya,_=load_training_lc([str(paths[0])],'preprocessing_group')
            tb,yb,_=load_training_lc([str(paths[1])],'preprocessing_group')
        np.testing.assert_equal(ta,tb)
        _,h,_=block_partition(ta,'preprocessing_group',CFG)
        np.testing.assert_equal(ya[~h],yb[~h])

    def test_cross_block_windows_excluded(self):
        t=np.arange(0,32,.01);y=np.zeros(len(t))
        e=epoch_measurements(t,y,8,0,.08,'same',self.cfg)
        self.assertTrue(e.failure_reason.str.contains('window_crosses_group_block').all())

    def test_uncertainty_requires_independent_blocks(self):
        e=pd.DataFrame(dict(usable=[True]*8,depth=np.linspace(.01,.02,8),block_id=[1]*8,
                            occupied_cadences=[4]*8,coverage=[1.]*8))
        s=summary(e,'same',self.cfg)
        self.assertEqual(s['n_epochs'],8); self.assertTrue(np.isnan(s['uncertainty']))
        self.assertEqual(s['reason'],'fewer_than_three_independent_blocks')

    def test_missing_odd_epochs_not_zero_depth(self):
        t,y=self.signal(period=2.31,phase=.2)
        epochs=np.floor(t/2.31-.2+.5).astype(int)
        e=epoch_measurements(t[epochs%2==0],y[epochs%2==0],2.31,.2,.081736,'x',self.cfg)
        s=summary(e[e.parity.eq('odd')],'x',self.cfg)
        self.assertEqual(s['n_epochs'],0);self.assertTrue(np.isnan(s['depth']))

    def test_doubled_primary_is_not_asserted_secondary(self):
        t,y=self.signal(period=2.31,phase=.2)
        r,_=measure_harmonic(t,y,4.62,'groupA',cfg=self.cfg)
        self.assertEqual(r['secondary_status'],'repeated_primary_or_equal_depth_binary_ambiguous')
        self.assertAlmostEqual(r['secondary_phase_separation'],.5,delta=.03)

    def test_distinct_depth_secondary_and_unsupported(self):
        s=lambda d:dict(depth=d,ci_low=d-.0001,ci_high=d+.0001)
        self.assertEqual(secondary_status(s(.01),s(.004),.5,1,True,self.cfg),'separate_event_supported_photometrically')
        self.assertEqual(secondary_status(s(.01),s(0),.5,1,True,self.cfg),'unsupported_held_depth')


if __name__=='__main__': unittest.main()
