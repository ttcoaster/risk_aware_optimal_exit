import tempfile
import unittest
from pathlib import Path
from src.reporting.inventory import schema, safe, digest, verify, rows
class TestInventory(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()
    def test_monitor(self):
        p=self.root/'train.monitor.csv'; p.write_text('#{}\nr,l,t\n1,2,3\n'); self.assertEqual(schema(p),['r','l','t'])
    def test_progress(self):
        p=self.root/'progress.csv'; p.write_text('time/total_timesteps,train/loss\n128,\n'); self.assertEqual(schema(p),['time/total_timesteps','train/loss'])
    def test_bad_monitor(self):
        p=self.root/'train.monitor.csv'; p.write_text('r,l,t\n'); self.assertRaises(ValueError,schema,p)
    def test_hash(self):
        p=self.root/'x'; p.write_text('a'); h=digest(p); verify(self.root,{'x':h}); p.write_text('b'); self.assertRaises(ValueError,verify,self.root,{'x':h})
    def test_path(self): self.assertRaises(ValueError,safe,self.root,'../outside')
    def test_rows(self):
        p=self.root/'x.csv'; p.write_text('policy,checkpoint\na,20480\n'); self.assertEqual(rows(p),[{'policy':'a','checkpoint':'20480'}])
