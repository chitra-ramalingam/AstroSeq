import unittest
import pandas as pd
from scripts.freeze_phase2_conservative_split import components,assign,validate,OLD,RESOLUTION,ROOT


class ConservativeSplitTests(unittest.TestCase):
    def test_transitive_components(self):
        self.assertEqual(components(['a','b','c','d'],[('a','b'),('c','b')]),[['a','b','c'],['d']])

    def test_exposure_propagates_to_entire_component(self):
        frame=pd.DataFrame({'epic_id':['a','b','c'],'partition':['train','test','test']})
        result=assign(frame,[('a','b'),('b','c')],{'a'})
        self.assertTrue(result.partition.eq('train').all())

    def test_majority_minimizes_changes_and_tie_uses_priority(self):
        frame=pd.DataFrame({'epic_id':['a','b','c','d','e'],'partition':['train','test','test','test','validation']})
        result=assign(frame,[('a','b'),('b','c'),('d','e')],set()).set_index('epic_id')
        self.assertEqual(result.at['a','partition'],'test')
        self.assertEqual(result.at['d','partition'],'validation')

    def test_order_independence(self):
        old=pd.read_csv(OLD/'PROPOSAL_epic_split.csv')
        pairs=pd.read_csv(RESOLUTION/'alias_pair_adjudication.csv')
        edges=list(zip(pairs.epic_a,pairs.epic_b))
        exposed=set(pd.read_csv(OLD/'encoder_exposure.csv').epic_id)
        pd.testing.assert_frame_equal(assign(old,edges,exposed),assign(old.iloc[::-1],[(b,a) for a,b in edges[::-1]],exposed))

    def test_real_population_components_exposure_and_minimum_changes(self):
        old=pd.read_csv(OLD/'PROPOSAL_epic_split.csv')
        pairs=pd.read_csv(RESOLUTION/'alias_pair_adjudication.csv')
        edges=list(zip(pairs.epic_a,pairs.epic_b))
        exposed=set(pd.read_csv(OLD/'encoder_exposure.csv').epic_id)
        actual=assign(old,edges,exposed)
        features=pd.read_parquet(ROOT/'data/phase2/phase2_full1798_feature_table.parquet')
        validate(actual,old,edges,exposed,features)
        self.assertEqual(len(actual),1798)
        self.assertEqual(actual.group_id.nunique(),1787)
        self.assertEqual(int(actual.component_size.gt(1).sum()),22)
        self.assertEqual(int(actual.partition.ne(actual.previous_partition).sum()),4)
        bad=actual.copy()
        bad.loc[bad.epic_id.eq('EPIC_211764271'),'partition']='test'
        with self.assertRaises(AssertionError):
            validate(bad,old,edges,exposed,features)


if __name__=='__main__':
    unittest.main()
