"""Synthetic CPU tests for the five supported preview policies and deferred work."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rc13tool
from demand13 import active,DemandReader
from progressive13 import scan
from read_hook13 import predict
from types import SimpleNamespace
import numpy as np
import unittest

class Synthetic:
    def __init__(self,value):self.value=value
    def forward_normalized(self,a):
        return np.clip(self.value+.01*a[2],.01,.99).astype('f4')

class Checks(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(813)
        self.x=self.rng.integers(1,240,(21,128,128),dtype='u1')
        self.v=np.ones((128,128),bool);self.v[:6]=False
    def test_edges(self):
        a=np.zeros(self.v.shape,'f4');a[:24]=1
        self.assertEqual(active(a,self.v)[0],False)
        a[32:60,32:60]=1
        self.assertEqual(active(a,self.v)[0],True)
        self.assertFalse(active(a,np.zeros_like(self.v))[0])
    def test_match(self):
        for high,mode,k in ((.15,'rc11',2),(.91,'D6_v2',12)):
            reader=Synthetic(high)
            policy=DemandReader(reader)
            score=policy(self.x,self.v,both=True)
            self.assertEqual(policy.calls,k)
            self.assertTrue(np.array_equal(score,DemandReader(reader,mode)(self.x,self.v,both=True)))
            self.assertFalse(score[:,~self.v].any())
    def test_hook(self):
        ct=self.rng.integers(0,255,(25,384,384),dtype='u1')
        mask=np.ones(ct.shape[1:],bool);mask[:4]=False
        for value,cost in ((.1,10),(.95,16)):
            stub=SimpleNamespace(predict=lambda v:np.full((len(v),384,384),value,dtype='f4'),weight=np.ones((384,384),'f4'),capacity=8)
            f,meta=predict('rc13',ct,mask,stub)
            self.assertEqual(meta['sites'],cost)
            self.assertFalse(f[:,:,~mask].any())
    def test_schedule(self):
        now=[0]
        def write(k,x,level):
            now[0]+=1
            return level
        load=lambda k:(self.x,self.v,'old')
        final,steps=scan(Synthetic(.91),[1,2],load,write,2.5,lambda:now[0])
        self.assertEqual(final,{1:0,2:0})
        self.assertFalse(steps[-1]['in_time'])
        def changing(k):return self.x,self.v,now[0]
        with self.assertRaises(ValueError):scan(Synthetic(.9),[1,2],changing,write,9,lambda:now[0])
if __name__=='__main__':unittest.main()
