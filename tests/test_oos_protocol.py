import unittest,tempfile
from pathlib import Path
from src.experiments.oos_protocol import check_hash, safe, verify_freeze, calendar, benchmarks, contrasts
from src.experiments.configuration import digest
class TestOOS(unittest.TestCase):
    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a'; p.write_text('a'); h=digest(p); check_hash(Path(d),'a',h); p.write_text('b')
            with self.assertRaises(ValueError): check_hash(Path(d),'a',h)
    def test_path(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): safe(Path(d),'../outside')
    def test_freeze_status(self):
        with self.assertRaises(ValueError): verify_freeze(dict(status='FROZEN',split='validation',test_evaluated=True))
    def test_calendar(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.csv'; p.write_text('episode_id,split\nfoo,train\n')
            with self.assertRaises(ValueError): calendar(p)
    def test_benchmarks(self):
        from dataclasses import asdict
        from src.policies.benchmarks import BenchmarkConfig
        f=dict(baseline_benchmarks=[f'B{i}' for i in range(8)],benchmarks=[dict(candidate='TR03',strategy='B5',**asdict(BenchmarkConfig(trailing_stop=.03)))])
        rows,aliases=benchmarks(f); self.assertEqual(len(rows),9); self.assertEqual(aliases['TR03'],'TR03')
    def test_contrasts(self):
        with self.assertRaises(ValueError): contrasts(set())
