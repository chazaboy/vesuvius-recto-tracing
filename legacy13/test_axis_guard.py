from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from axis_guard import axis_review
import numpy as np

class Test(unittest.TestCase):
    def test_case(self):
        a=np.ones((1,7),bool)
        a[0,6]=False
        b=np.array([[1,1,1,1,1,0,1]],bool)
        c=np.array([[0,0,0,0,1,0,0]],bool)
        t=np.array([[1,0,2,1,1,1,1]],np.uint8)
        m=np.array([[1,0,1,0,1,1,0]],np.uint8)
        o=np.array([[0,0,1,0,0,0,1]],np.uint8)
        r=axis_review(a,b,c,t,m,o)
        self.assertEqual(np.flatnonzero(r.accepted).tolist(),[0])
        self.assertEqual(np.flatnonzero(r.opposed).tolist(),[2,4])
        self.assertEqual(np.flatnonzero(r.unknown).tolist(),[1,3,5])
        self.assertEqual(np.flatnonzero(r.secondary_missing).tolist(),[1])
        self.assertEqual(np.flatnonzero(r.secondary_inconclusive).tolist(),[3])
        self.assertEqual(np.flatnonzero(r.secondary_opposition).tolist(),[2])
        self.assertEqual(np.flatnonzero(r.original_opposition).tolist(),[4])
    def test_fail_closed(self):
        good=np.ones((2,2),bool)
        ones=good.astype('u1')
        for m in (ones[:1], -ones.astype(int), ones.astype(float), ones*255):
            with self.assertRaises(ValueError):axis_review(good,good,~good,ones,m,ones)
        with self.assertRaises(ValueError):axis_review(good,good,~good,ones,ones,ones)
        with self.assertRaises(TypeError):axis_review(ones,good,~good,ones,ones,ones)
    def test_empty(self):
        a=np.zeros((4,4),bool)
        b=np.zeros_like(a,dtype=int)
        result=axis_review(a,a,a,b,b,b)
        self.assertFalse(any(x.any() for x in result))
if __name__=='__main__':unittest.main()

