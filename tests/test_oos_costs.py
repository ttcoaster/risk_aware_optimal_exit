import unittest
from src.oos.costs import scenario
class TestCosts(unittest.TestCase):
    def setUp(self): self.e={'costs':dict(commission_rate=.001,sell_tax_rate=.002,slippage_rate=.001),'initial_shares':100}
    def test_half(self): self.assertEqual(scenario(self.e,.5)['costs']['sell_tax_rate'],.001)
    def test_double(self): self.assertEqual(scenario(self.e,2)['costs']['commission_rate'],.002)
    def test_identity(self): self.assertEqual(scenario(self.e,1),self.e)
    def test_immutable(self): scenario(self.e,2); self.assertEqual(self.e['costs']['sell_tax_rate'],.002)
    def test_invalid(self):
        with self.assertRaises(ValueError): scenario(self.e,3)
