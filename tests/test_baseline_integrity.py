import unittest,tempfile
from pathlib import Path
import pandas as pd
from src.experiments.baseline_integrity import verify_hashes,compare
from src.experiments.configuration import digest
class TestBaselineIntegrity(unittest.TestCase):
    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a'; p.write_text('a'); h=digest(p); verify_hashes(d,{'a':h}); p.write_text('b')
            with self.assertRaises(ValueError): verify_hashes(d,{'a':h})
    def test_missing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): verify_hashes(d,{'a':'x'})
    def test_compare(self):
        compare(pd.DataFrame({'x':[1.]}),pd.DataFrame({'x':[1]}))
        with self.assertRaises(AssertionError): compare(pd.DataFrame({'x':[2]}),pd.DataFrame({'x':[1]}))
