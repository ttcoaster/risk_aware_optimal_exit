import unittest
from src.envs.action_ablation import effective_action
class TestActionAblation(unittest.TestCase):
    def test_binary(self):
        self.assertEqual([effective_action('A0',a,100) for a in (0,1)],[0,4])
    def test_minimum_one(self):
        for n in range(1,101):
            for a in range(5):
                self.assertEqual(n*effective_action('A2',a,n)//4,max(1,n*a//4) if a else 0)
    def test_invalid(self):
        with self.assertRaises(ValueError): effective_action('A0',2,100)
