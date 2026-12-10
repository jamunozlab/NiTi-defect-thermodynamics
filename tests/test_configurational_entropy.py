import unittest
import numpy as np
from configurational_entropy import *

class Tests(unittest.TestCase):
    def test_ordered(self):
        a=np.ones((20,20,20,2),int); a[...,1]=2
        c,p,alpha=pair_statistics(a)
        np.testing.assert_allclose(alpha,[[1,-1],[-1,1]])
        self.assertAlmostEqual(entropy_srd(p),0)
        self.assertAlmostEqual(entropy_ideal_sublattices(a),0)
    def test_random_limit(self):
        c=np.array([.49,.51]); p=np.outer(c,c)
        self.assertAlmostEqual(entropy_srd(p),-sum(c*np.log(c)))
    def test_legacy_equivalence(self):
        rng=np.random.default_rng(12345)
        for x in [.49,.5,.52]:
            a=rng.choice([1,2],size=(20,20,20,2),p=[x,1-x])
            c,p,w=pair_statistics(a)
            # Literal algebra of legacy formula, expressed using its four terms.
            s=0
            for i in range(2):
                for j in range(2):
                    if w[i,j]!=1:
                        s+=c[i]*c[j]*(1-w[i,j])*np.log1p(c[1-i]/c[i]*(1-w[1-i,j])/(1-w[i,j]))
            self.assertAlmostEqual(s,entropy_srd(p))
    def test_pairs(self):
        a=np.ones((20,20,20,2),int); a[...,1]=2
        rng=np.random.default_rng(12345)
        for i in (0,1):
            q=np.unravel_index(rng.choice(8000,160,replace=False),(20,20,20))
            a[q+(np.full(160,i),)]=2-i
        c,p,w=pair_statistics(a)
        self.assertAlmostEqual(c[0],.5)
        self.assertAlmostEqual(entropy_ideal_sublattices(a),-.02*np.log(.02)-.98*np.log(.98))
        self.assertGreater(entropy_srd(p),0)
    def test_vacancy_rejected(self):
        a=np.ones((2,2,2,2),int); a[0,0,0,0]=0
        with self.assertRaises(ValueError): pair_statistics(a)

if __name__=='__main__': unittest.main()
