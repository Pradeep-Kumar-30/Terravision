"""Offline correctness tests. Run with python -m unittest discover -s standalone."""
import unittest
import numpy as np
from vision import composite, paths, render
from scene import pose

class TestRenderer(unittest.TestCase):
    def test_empty_ray_is_white(self):
        result=render(pose(.1,.2),.7,(7,9),np.zeros((16,)*3,int),np.zeros((1,4)))
        np.testing.assert_allclose(result,1)

    def test_depth_order(self):
        grid=np.zeros((32,)*3,int)
        grid[:,:16,:]=1
        grid[:,16:,:]=2
        ids=paths(pose(0,0),.65,(5,5),np.array([12]),grid)
        self.assertEqual(ids[0,0],1)
        self.assertIn(2,ids[0])

    def test_opacity_and_color_derivatives(self):
        table=np.array([[0.,0.,0.,0.],[.8,.4,.1,.3],[.2,.7,.6,.65]])
        ids=np.array([[1,2,1,0]])
        target=np.array([[.37,.29,.95]])
        _,grad=composite(table,ids,target)
        def loss():
            return .5*((composite(table,ids)-target)**2).sum()
        eps=1e-6
        for i in (1,2):
            for j in range(4):
                value=table[i,j]
                table[i,j]=value+eps
                plus=loss()
                table[i,j]=value-eps
                minus=loss()
                table[i,j]=value
                self.assertAlmostEqual(grad[ids==i,j].sum(),(plus-minus)/(2*eps),places=7)

if __name__=='__main__':
    unittest.main()
