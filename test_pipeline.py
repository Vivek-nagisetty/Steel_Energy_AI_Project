import unittest
import pandas as pd
from pipeline import ROOT, load_data, features, next_features, TARGET
class PipelineTest(unittest.TestCase):
    def setUp(self): self.d=load_data(ROOT/'data/Steel_industry_data.csv').head(800)
    def test_no_current_target_leakage(self):
        a=features(self.d); b=self.d.copy(); b.loc[700,TARGET]+=999; pd.testing.assert_series_equal(a.loc[700],features(b).loc[700])
    def test_next_feature(self):
        t,x=next_features(self.d); self.assertEqual(t,self.d.date.iloc[-1]+pd.Timedelta(minutes=15)); self.assertEqual(x.lag_1.iloc[0],self.d[TARGET].iloc[-1]); self.assertFalse(x.isna().any().any())
    def test_short_history(self):
        with self.assertRaises(ValueError): next_features(self.d.head(20))
if __name__=='__main__': unittest.main()
