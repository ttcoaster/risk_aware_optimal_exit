import unittest
from src.oos.evaluation import validate_grid,group_rows
class TestOOS(unittest.TestCase):
    def test_grid(self):
        validate_grid([dict(policy='p',episode_id='e',split='test')],['p'],['e'],'test')
    def test_duplicate(self):
        r=dict(policy='p',episode_id='e',split='test')
        with self.assertRaises(ValueError): validate_grid([r,r],['p'],['e'],'test')
    def test_split(self):
        with self.assertRaises(ValueError): validate_grid([dict(policy='p',episode_id='e',split='validation')],['p'],['e'],'test')
    def test_missing(self):
        with self.assertRaises(ValueError): validate_grid([],['p'],['e'],'test')
