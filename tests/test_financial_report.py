import unittest,tempfile,json
from pathlib import Path
import pandas as pd
from src.reporting.financial_report import grid,parity,read_run,digest
class TestFinancialReport(unittest.TestCase):
    def test_grid(self): grid(pd.DataFrame({'a':[1,2]}),['a'],2)
    def test_duplicate(self):
        with self.assertRaises(ValueError): grid(pd.DataFrame({'a':[1,1]}),['a'],2)
    def test_parity(self):
        a=pd.DataFrame({'a':[1],'v':[.1]}); parity(a,a,['a'],['v'])
        with self.assertRaises(ValueError): parity(a,a.assign(v=.2),['a'],['v'])
    def test_hash(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); f=p/'a.csv'; f.write_text('a\n1\n'); (p/'run.json').write_text(json.dumps({'status':'PASS','training_performed':False,'new_test_evaluation':False,'output_hashes':{'a.csv':digest(f)}})); read_run(p,['a.csv']); f.write_text('a\n2\n')
            with self.assertRaises(ValueError): read_run(p,['a.csv'])
    def test_scope(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); (p/'run.json').write_text(json.dumps({'status':'PASS','training_performed':True,'new_test_evaluation':False}));
            with self.assertRaises(ValueError): read_run(p,[])
