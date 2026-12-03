import unittest
import numpy as np
from src.oos.statistics import weights,holm,ceq_samples,inference
class TestStatistics(unittest.TestCase):
    def test_weights(self):
        w=weights(45,6,100,42); np.testing.assert_allclose(w.sum(1),1); np.testing.assert_array_equal(w,weights(45,6,100,42)); self.assertTrue((w>=0).all())
    def test_holm(self):
        np.testing.assert_allclose(holm([.04,.01,.03]),[.06,.03,.06])
    def test_ceq(self):
        x=np.arange(24).reshape(3,4,2)/100; expected=(x.mean((0,1))-1.5*x.var((0,1))).mean(); self.assertAlmostEqual(ceq_samples(x,np.ones((1,3))/3)[0],expected)
    def test_identical(self):
        x=np.arange(24).reshape(3,4,2)/100; r=inference(x,x,weights(3,2,100,42)); self.assertEqual(r['p_raw'],1); self.assertEqual(r['delta_ceq'],0); self.assertEqual(r['ci_low'],0)
    def test_constant(self):
        a=np.full((45,8,5),.02); b=np.zeros((45,8,1)); r=inference(a,b,weights(45,6,5000,42)); self.assertAlmostEqual(r['delta_ceq'],.02); self.assertAlmostEqual(r['p_raw'],1/5001); self.assertAlmostEqual(r['ci_low'],.02)
