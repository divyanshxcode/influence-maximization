import unittest
import numpy as np
from scipy.sparse import csr_matrix
from src.rr_native import candidate_rr_seeds
from policy import choose, make_pool, verify, pool_size

class Tests(unittest.TestCase):
    def setUp(self):
        self.g=csr_matrix((np.ones(1000,dtype=np.float32)*.5,(np.arange(1000),(np.arange(1000)+1)%1000)),shape=(1000,1000))
        self.r=self.g.T.tocsr()
    def test_pools(self):
        self.assertEqual([pool_size(x,20) for x in (.1,.4,.9)],[100,300,600])
        c,ratio=make_pool(self.g,self.r,20)
        self.assertEqual(len(set(c)),600)
        self.assertEqual(ratio,1)
    def test_eligible(self):
        self.assertEqual(choose(self.g,eligible=[])[0],[])
        self.assertEqual(set(choose(self.g,eligible=[1,3,3,4,-5],initial=20,cap=20)[0]),{1,3,4})
        self.assertEqual(choose(self.g,k=0)[0],[])
    def test_verification(self):
        self.assertTrue(verify([1,1,1,2])[2])
        self.assertFalse(verify([0,0,0,1])[2])
        self.assertFalse(verify([-3,0,0,-1])[2])
    def test_prefix(self):
        opts=dict(initial=600,step=200,cap=1101,seed=317)
        s,_,info=choose(self.g,self.r,threads=1,**opts)
        s2,_,info2=choose(self.g,self.r,threads=8,**opts)
        self.assertEqual(s,s2)
        self.assertEqual(info['history'],info2['history'])
        self.assertEqual(info['rr'],1101)
        pool,_=make_pool(self.g,self.r,20)
        check=candidate_rr_seeds(self.r,pool,20,fixed_rr=info['rr'],seed=317)[0]
        self.assertEqual(info['initial'],check)
        self.assertEqual(s,info['proposal'] if info['accepted'] else info['initial'])
    def test_early_stop(self):
        s,_,info=choose(self.g,k=3,eligible=[11,12,13],initial=800,step=400,cap=2400)
        self.assertTrue(info['stable'])
        self.assertEqual(info['rr'],1600)
        self.assertEqual(set(s),{11,12,13})

if __name__=='__main__':
    unittest.main()
