import unittest
import numpy as np
from lock import relight
from optical import optical

class TestOptics(unittest.TestCase):
    def setUp(self):
        mask=np.zeros((64,64),'f')
        mask[10:54,10:54]=1
        points=np.argwhere(mask>0)
        rgb=np.full((len(points),3),185,'f')
        self.z=dict(mask=mask,address=points,weight=np.ones(len(points)),rgb=rgb)
        self.a=np.full((64,64,3),50,'f')
        self.args=(self.z,rgb,self.a,0*self.a,0*self.a,[(32,32,9,9)])

    def test_protected(self):
        raw,locked,_=relight(*self.args)
        self.assertTrue((locked[32,32]==50).all())
        self.assertTrue((raw[32,32]==185).all())
        self.assertTrue((locked[15,32]==185).all())

    def test_border_and_identity(self):
        for sigma in [0,.62]:
            out=optical(*self.args,self.a+135,[[1,0,0],[0,1,0]],sigma)
            np.testing.assert_array_equal(out[:10],self.a[:10])
            self.assertTrue((out[32,32]==50).all())
            self.assertTrue((out[16,32]==185).all())

    def test_no_coverage(self):
        self.z['weight'][:]=1
        self.z['mask'][:]=0
        raw,locked,_=relight(*self.args)
        np.testing.assert_array_equal(raw,self.a)
        np.testing.assert_array_equal(locked,self.a)
