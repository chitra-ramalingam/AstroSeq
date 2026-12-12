import unittest
import numpy as np
import pandas as pd
from scripts import experiment_phase2_v1_plus_harmonics_2_1 as exp


class SupplementaryTests(unittest.TestCase):
    def table(self):
        rows=[]
        for eid,status in [('ok','completed'),('abstain','completed'),('unknown','scientific_input_failure')]:
            for role in exp.ROLES:
                row=dict(epic_id=eid,period_role=role,generation_status=status)
                for _,sources,_,_ in exp.SPEC:
                    for col in sources:
                        if col!='generation_status':row[col]=np.nan if eid=='unknown' else 0.
                for event in ['primary','secondary']:
                    row[event+'_depth']=.01 if eid=='ok' else np.nan
                    row[event+'_interval_low']=.008 if eid=='ok' else np.nan
                    row[event+'_interval_high']=.012 if eid=='ok' else np.nan
                rows.append(row)
        return pd.DataFrame(rows)

    def test_cap_order_and_no_metadata_predictors(self):
        got=exp.supplement(self.table(),['ok','abstain','unknown'])
        self.assertEqual(got.shape,(3,36));self.assertEqual(len(exp.SPEC),12)
        expected=['v2_'+role+'_'+name for role in exp.ROLES for name,_,_,_ in exp.SPEC]
        self.assertEqual(list(got.columns),expected)
        self.assertFalse(any(any(token in col for token in ['group_id','epic_id','path','reason','generation_status']) for col in got.columns))

    def test_missing_preserved_and_unknown_not_false(self):
        got=exp.supplement(self.table(),['unknown','ok','abstain'])
        for role in exp.ROLES:
            self.assertEqual(got.loc['ok','v2_'+role+'_primary_depth_available'],1.)
            self.assertEqual(got.loc['abstain','v2_'+role+'_primary_depth_available'],0.)
            self.assertTrue(np.isnan(got.loc['unknown','v2_'+role+'_primary_depth_available']))
            self.assertTrue(np.isnan(got.loc['unknown','v2_'+role+'_primary_geometry_unstable']))
            self.assertAlmostEqual(got.loc['ok','v2_'+role+'_primary_envelope_width'],.004)
            self.assertTrue(np.isnan(got.loc['abstain','v2_'+role+'_primary_envelope_width']))
        self.assertTrue(got.loc['unknown'].isna().all())

    def test_duplicates_fail_without_dropping_hosts(self):
        t=self.table()
        with self.assertRaises(ValueError):exp.supplement(pd.concat([t,t.iloc[:1]]),['ok','abstain','unknown'])

    def test_paired_bootstrap_deterministic_and_zero_for_identical_models(self):
        y=np.tile([0,1,2],20);groups=np.repeat(np.arange(20),3)
        pred=y.copy();pred[0]=1
        a,values=exp.bootstrap(y,pred,pred,groups,seed=7,replicates=200)
        b,again=exp.bootstrap(y,pred,pred,groups,seed=7,replicates=200)
        self.assertEqual(a,b);self.assertEqual(values,again);self.assertEqual(set(values),{0.})
        self.assertTrue(a['spans_zero']);self.assertEqual(a['n_groups'],20)

    def test_whole_group_weighting_and_reduction_sign(self):
        y=np.tile([0,1,2],20);groups=np.repeat(np.arange(20),3)
        old=np.tile([1,0,2],20);new=y.copy()
        _,values=exp.bootstrap(y,old,new,groups,replicates=100)
        self.assertEqual(set(values),{1.})
        w=np.repeat(np.arange(1,21),3)
        self.assertEqual(exp.directed(y,old,w)['mean_directed_error'],1.)

    def test_gate_spanning_zero_inconclusive(self):
        old=dict(mean_directed_error=(19/258+15/66)/2,candidate_to_eb_rate=19/258,eb_to_candidate_rate=15/66)
        new=dict(mean_directed_error=.10,candidate_to_eb_rate=.05,eb_to_candidate_rate=.15,candidate_eb_to_noise_count=8,noise_recall=.5)
        self.assertEqual(exp.gate(new,old,.73,.7283404955495069,{'reduction_ci_low':-.01})['conclusion'],'inconclusive')
        self.assertEqual(exp.gate(new,old,.73,.7283404955495069,{'reduction_ci_low':.001})['conclusion'],'passes the development gate')
        new['candidate_eb_to_noise_count']=9
        self.assertEqual(exp.gate(new,old,.73,.7283404955495069,{'reduction_ci_low':.001})['conclusion'],'does not improve sufficiently')

    def test_bootstrap_matches_manual_paired_cluster_draws(self):
        y=np.tile([0,0,1,2],8);groups=np.repeat(np.arange(8),4)
        old=y.copy();new=y.copy();old[[0,4,10,18]]=1-old[[0,4,10,18]]
        new[[8,14]]=1-new[[8,14]]
        _,actual=exp.bootstrap(y,old,new,groups,seed=23,replicates=100)
        rng=np.random.default_rng(23);expected=[]
        for _ in range(100):
            selected=rng.integers(0,8,size=8)
            indices=np.concatenate([np.flatnonzero(groups==g) for g in selected])
            expected.append(exp.directed(y[indices],old[indices])['mean_directed_error']-exp.directed(y[indices],new[indices])['mean_directed_error'])
        np.testing.assert_array_equal(actual,expected)

    def test_same_v1_recipe(self):
        self.assertEqual(exp.v1.PARAMS['iterations'],600)
        self.assertEqual(exp.v1.PARAMS['thread_count'],4)
        self.assertEqual(exp.v1.PARAMS['random_seed'],20260908)
        self.assertEqual(exp.v1.PARAMS['auto_class_weights'],'Balanced')


if __name__=='__main__':unittest.main()
