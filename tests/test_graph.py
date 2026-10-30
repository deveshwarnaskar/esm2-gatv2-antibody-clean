import unittest
import torch
from antibody_graph.model import CrossGraph

def backbone(ca):
    atoms=torch.tensor([[-0.3,1.,0.],[0.,0.,0.],[1.,0.,0.],[1.1,-1.1,0.4]])
    return atoms[None,:,:]+ca[:,None,:]

class TestGraph(unittest.TestCase):
    def test_no_graph_zero(self):
        net=CrossGraph("no_graph").eval()
        t=torch.randn(3,128);b=torch.randn(2,128)
        edges=torch.tensor([[0,1,2],[0,0,1]])
        a=backbone(torch.randn(3,3));c=backbone(torch.randn(2,3))
        self.assertTrue(torch.equal(net(t,b,edges,a,c),torch.zeros_like(b)))
    def test_empty_neighbors_zero(self):
        torch.manual_seed(3)
        net=CrossGraph("gatv2").eval()
        t=torch.randn(2,128);b=torch.randn(3,128)
        edges=torch.tensor([[0,1],[0,1]])
        a=backbone(torch.randn(2,3));c=backbone(torch.randn(3,3))
        out=net(t,b,edges,a,c)
        self.assertTrue(torch.equal(out[2],torch.zeros_like(out[2])))
    def test_rotation_invariance(self):
        torch.manual_seed(4)
        net=CrossGraph("gatv2").eval()
        t=torch.randn(3,128);b=torch.randn(2,128)
        edges=torch.tensor([[0,1,2],[0,0,1]])
        a=backbone(torch.randn(3,3));c=backbone(torch.randn(2,3))
        R=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        self.assertTrue(torch.allclose(net(t,b,edges,a,c),
             net(t,b,edges,a@R,c@R),atol=2e-5,rtol=2e-5))

if __name__=="__main__":
    unittest.main()
