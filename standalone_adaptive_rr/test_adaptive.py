import unittest
import numpy as np
from scipy.sparse import csr_matrix
from adaptive import adaptive_structural_rr,select,rr,shortlist


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        # Greedy A reaches 6 leaves, B and C together reach all 10.
        x=np.zeros((13,13),dtype=np.float32)
        x[0,3:9]=1
        x[1,[3,4,5,9,10]]=1
        x[2,[6,7,8,11,12]]=1
        self.f=csr_matrix(x)
        self.rev=self.f.T.tocsr()

    def test_improvement(self):
        s,initial,info=select(self.rev,[0,1,2],2,fixed_rr=5000)
        self.assertIn(0,initial)
        self.assertEqual(set(s),{1,2})
        self.assertEqual(info['swaps'],1)
        self.assertGreater(info['gain'],0)
        self.assertEqual(rr.paired_spread_csr_eval(self.f,[s],trials=1)[0,0],12)

    def test_threshold_and_threads(self):
        for threads in (1,8):
            s,old,info=select(self.rev,[0,1,2],2,threads=threads,fixed_rr=5000,min_gain=5001)
            baseline=rr.candidate_rr_seeds(self.rev,[0,1,2],2,fixed_rr=5000,num_threads=1)[0]
            self.assertEqual(baseline,s)
            self.assertEqual(old,s)
            self.assertEqual(info['gain'],0)

    def test_eligibility(self):
        for allowed,expected in [([],set()),([1,2,1,-1,25],{1,2})]:
            s,_=adaptive_structural_rr(self.f,k=5,eligible=allowed,fixed_rr=100)
            self.assertEqual(set(s),expected)
        self.assertEqual(select(self.rev,[0,1],k=0)[0],[])

    def test_disconnected(self):
        f=csr_matrix((400,400),dtype=np.float32)
        p=shortlist(f,f)
        self.assertEqual(len(set(p)),300)
        s,old,info=select(f,p,20,fixed_rr=2000)
        self.assertEqual(s,old)
        self.assertEqual(len(set(s)),20)

if __name__=='__main__':
    unittest.main()
