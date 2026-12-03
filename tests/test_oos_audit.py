import unittest
import pandas as pd
from src.oos.audit import grid,parity
class TestAudit(unittest.TestCase):
    def setUp(self): self.d=pd.DataFrame(dict(policy=['p','p'],episode_id=['a','b'],split=['test','test'],terminal_return=[.1,.2]))
    def test_grid(self): grid(self.d,{'p'},{'a','b'})
    def test_duplicate(self):
        with self.assertRaises(ValueError): grid(pd.concat([self.d,self.d]),{'p'},{'a','b'})
    def test_split(self):
        with self.assertRaises(ValueError): grid(self.d.assign(split='validation'),{'p'},{'a','b'})
    def test_parity(self): self.assertEqual(parity(self.d,self.d,['episode_id'],'terminal_return'),0)
    def test_mismatch(self):
        with self.assertRaises(ValueError): parity(self.d,self.d.assign(terminal_return=0),['episode_id'],'terminal_return')
