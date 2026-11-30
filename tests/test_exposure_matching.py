import unittest
from src.evaluation.exposure_matching import schedule,action_at,match
class TestExposureMatching(unittest.TestCase):
    def test_fixed(self):
        self.assertEqual([action_at(schedule('EM1',3),i) for i in range(1,5)],[0,0,4,4])
        self.assertEqual(action_at(schedule('EM1',61),60),0)
    def test_partial(self):
        self.assertEqual(schedule('EM2',60),((15,1),(30,2),(45,2),(60,4)))
        self.assertEqual(schedule('EM2',1),((1,4),))
    def test_random(self):
        for i in range(100):
            x=schedule('EM3',30,str(i)); self.assertEqual(x,schedule('EM3',30,str(i))); self.assertTrue(25<=x[0][0]<=35)
    def test_matching(self):
        self.assertEqual(match(.25,{2:.5,1:0}),1)
        with self.assertRaises(ValueError): match(float('nan'),{1:0})
