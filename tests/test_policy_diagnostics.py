import unittest
import pandas as pd
from src.experiments.policy_diagnostics import check,diagnose
class TestDiagnostics(unittest.TestCase):
    def test_guard(self):
        with self.assertRaises(ValueError): check(False,'bad')
    def test_grid(self):
        x=pd.DataFrame({'policy':['B0']})
        with self.assertRaisesRegex(ValueError,'policy grid'): diagnose(x,x,set())
