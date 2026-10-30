"""Checkpoint-compatible V68 local-frame graph and ESM correction model.
Preserves the exact forward arithmetic of V72 model definition.
The original pretrained language/structural weights stay frozen.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .foundation import AA

class CrossGraph(nn.Module):
 def __init__(self,attention):
  super().__init__()
  self.attention=attention
  self.q=nn.Linear(128,64)
  self.k=nn.Linear(128,64)
  self.v=nn.Linear(128,64)
  self.edge=nn.Linear(4,64)
  self.score=nn.Linear(64,1,bias=False)
  self.out=nn.Linear(64,128)
  self.norm=nn.LayerNorm(128)
 def forward(self,target,binder,edges,coords_t,coords_b):
  ti=edges[0].long();bi=edges[1].long()
  if self.attention=="no_graph":return torch.zeros_like(binder)
  if ti.numel()==0:return torch.zeros_like(binder)
  # Four strictly structural edge inputs, no native AA targets
  # V68: invariant edge orientation in the binder N/CA/C local frame.
  # Same physical complex under global SO(3) must have identical scores.
  v=coords_t[ti,1,:]-coords_b[bi,1,:]
  dst=v.norm(dim=-1).clamp_min(1.e-5)
  backbone_x=coords_b[bi,2,:]-coords_b[bi,1,:]  # CA -> C
  ex=F.normalize(backbone_x,dim=-1,eps=1.e-6)
  backbone_y=coords_b[bi,0,:]-coords_b[bi,1,:]  # CA -> N
  ortho_y=backbone_y-(backbone_y*ex).sum(-1,keepdim=True)*ex
  ey=F.normalize(ortho_y,dim=-1,eps=1.e-6)
  ez=torch.cross(ex,ey,dim=-1)
  local_direction=torch.stack((
      (v*ex).sum(-1),(v*ey).sum(-1),(v*ez).sum(-1)),dim=-1)/dst[:,None]
  efeat=torch.cat((local_direction,(dst/12.0)[:,None]),dim=-1)
  q=self.q(binder[bi]);k=self.k(target[ti]);vv=self.v(target[ti])
  if self.attention=="gatv2":
   s=self.score(F.leaky_relu(q+k+self.edge(efeat),0.2)).squeeze(-1)
   max_per=torch.full((len(binder),),-1e9,device=s.device)
   max_per.scatter_reduce_(0,bi,s,reduce="amax",include_self=True)
   w=(s-max_per[bi]).exp()
  else:
   # Mean aggregation: trainable value path but no learned attention
   w=torch.ones((len(ti),),dtype=vv.dtype,device=vv.device)
  den=torch.zeros((len(binder),),device=vv.device).scatter_add_(0,bi,w).clamp_min(1.e-9)
  msg=torch.zeros((len(binder),vv.shape[-1]),device=vv.device)
  msg.index_add_(0,bi,w[:,None]*vv)
  msg=msg/den[:,None]
  # V66: exclude learned projection bias from residues with zero antigen edges.
  has_neighbor=torch.bincount(bi,minlength=len(binder))>0
  graph_output=self.norm(self.out(msg))
  return torch.where(has_neighbor[:,None],graph_output,torch.zeros_like(graph_output))


class GraphESM(nn.Module):
 def __init__(self,backbone,alphabet,attention):
  super().__init__()
  self.backbone=backbone.requires_grad_(False).eval()
  self.alphabet=alphabet
  self.attention=attention
  self.graph=CrossGraph(attention)
  self.struct_fc=nn.Linear(128,320)
  self.graph_fc=nn.Linear(128,320,bias=False)
  self.head=nn.Sequential(nn.LayerNorm(320+128),nn.Linear(448,128),
            nn.GELU(),nn.Linear(128,20))
  # near-zero residual initialization preserves CMLM original before training
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
  self.mix=nn.Parameter(torch.tensor(-2.0))
  self.injection=nn.Parameter(torch.tensor(-2.0))
 def train(self,mode=True):
  super().train(mode)
  self.backbone.eval()
  return self
 def forward(self,row,feat,device):
  target=feat["target_h"].to(device=device,dtype=torch.float32)
  binder=feat["binder_h"].to(device=device,dtype=torch.float32)
  prior=feat["prior"].to(device)
  c_t=row["target_coords"].to(device)
  c_b=row["binder_coords"].to(device)
  edges=row["edge_index"].to(device)
  context=self.graph(target,binder,edges,c_t,c_b)
  guess=prior.argmax(-1)
  seq="".join(AA[j] for j in guess.tolist())
  toks=torch.tensor([[self.alphabet.cls_idx]+
        [self.alphabet.get_idx(a) for a in seq]+[self.alphabet.eos_idx]],
        device=device,dtype=torch.long)
  delta=self.struct_fc(binder)+self.graph_fc(context)
  delta=delta*torch.sigmoid(self.injection)
  def alter(module,args,output):
   if isinstance(output,tuple):
    x=output[0]
    # upstream ESM TransformerLayer outputs [T,B,D]
    edit=torch.cat((torch.zeros_like(x[:1]),delta[:,None,:],
                   torch.zeros_like(x[-1:])),dim=0)
    return (x+edit,)+output[1:]
   x=output
   edit=torch.cat((torch.zeros_like(x[:1]),delta[:,None,:],
                   torch.zeros_like(x[-1:])),dim=0)
   return x+edit
  hook=self.backbone.layers[0].register_forward_hook(alter)
  try:
   res=self.backbone(toks,repr_layers=[6])
  finally:hook.remove()
  h=res["representations"][6][0,1:-1]
  correction=self.head(torch.cat((h,binder),dim=-1))
  # Frozen ESM's real layer 2-6 output influences the residual correction.
  return prior+torch.sigmoid(self.mix)*correction


def loss_for(logits,row,device):
 native=torch.tensor([AA.index(a) for a in row["binder_seq"]],
         device=device,dtype=torch.long)
 mask=row["contact_mask"].to(device)
 losses=F.cross_entropy(logits,native,reduction="none")
 weights=torch.where(mask,3.0,1.0)
 nll=(weights*losses).sum()/weights.sum()
 return nll,native,mask
