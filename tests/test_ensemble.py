import unittest
import torch
from antibody_graph.inference import blend_logits

class TestEnsemble(unittest.TestCase):
    def test_no_disagreement_implies_same_as_baseline(self):
        q=torch.tensor([[3.,0.],[3.,0.]])
        g=torch.tensor([[0.,4.],[0.,4.]])
        o=blend_logits({"11_no_graph":q,"23_no_graph":q,"11_gatv2":g,"23_gatv2":g})
        self.assertTrue(torch.equal(o["baseline"],o["gated"]))
    def test_only_disagreement_positions_are_changed(self):
        a=torch.tensor([[3.,0.],[0.,4.]])
        b=torch.tensor([[0.,4.],[0.,4.]])
        g=torch.tensor([[8.,1.],[1.,8.]])
        o=blend_logits({"11_no_graph":a,"23_no_graph":b,"11_gatv2":g,"23_gatv2":g})
        self.assertFalse(torch.equal(o["gated"][0],o["baseline"][0]))
        self.assertTrue(torch.equal(o["gated"][1],o["baseline"][1]))

if __name__=="__main__":
    unittest.main()
