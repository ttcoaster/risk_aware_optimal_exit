import unittest
import pandas as pd
from src.reporting.ablation_report import PAIRS,METRICS,synthesize
class TestAblationReport(unittest.TestCase):
    def inputs(self):
        groups=sorted({g for _,a,b in PAIRS for g in (a,b)})
        v=pd.DataFrame([dict(group=g,checkpoint=102400,**{m:i/1000 for m in METRICS}) for i,g in enumerate(groups)])
        o=v.drop(columns=METRICS[4:]).assign(role='fixed'); b=v[['group']+METRICS[4:6]].assign(role='fixed',allowed_no_fill_rate_mean=0.,blocked_rate_mean=0.)
        s=pd.DataFrame([dict(left=a,right=b,delta_ceq=(groups.index(a)-groups.index(b))/1000,block_length=6,role='fixed',ci_low=-1,ci_high=1,p_raw=.5,p_holm=1.,reject_05=False) for _,a,b in PAIRS]+[dict(left=str(i),right='B0',block_length=6,role='fixed') for i in range(51)])
        return v,o,b,s
    def test_grid(self):
        d,g=synthesize(*self.inputs()); self.assertEqual((len(d),len(g)),(17,17))
    def test_missing(self):
        v,o,b,s=self.inputs(); self.assertRaises(ValueError,synthesize,v.iloc[1:],o,b,s)
    def test_parity(self):
        v,o,b,s=self.inputs(); s.loc[0,'delta_ceq']=1; self.assertRaises(ValueError,synthesize,v,o,b,s)
    def test_checkpoint(self):
        v,o,b,s=self.inputs(); o.loc[0,'checkpoint']=20480; self.assertRaises(ValueError,synthesize,v,o,b,s)
    def test_duplicate(self):
        v,o,b,s=self.inputs(); self.assertRaises(ValueError,synthesize,v,o,b,pd.concat([s.iloc[:-1],s.iloc[:1]]))
