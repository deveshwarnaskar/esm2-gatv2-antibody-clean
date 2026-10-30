"""Frozen pretrained ESM2/ByProt CMLM loader and prior cache.
Source: V68; exact model definitions retained for checkpoint compatibility.
Only call torch.load(weights_only=False) for TRUSTED local provenance.
"""
import os,sys,torch,random,time,json,math,pathlib,hashlib,zipfile
from torch import nn
from torch.nn import functional as F
import numpy as np

AA="ACDEFGHIKLMNPQRSTVWY"
CMLM_AA="ARNDCQEGHILKMFPSTWYV"
CMLM_ORDER=[CMLM_AA.index(a) for a in AA]

def set_seed(n):
 random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)


def load_pretrained(asset_root,device):
 sys.path.insert(0,str(asset_root))
 import esm
 from byprot.encoder import MPNNEncoder
 from byprot.decoder import MPNNSequenceDecoder
 import argparse
 # Kaggle PyTorch >=2.6 uses weights_only=True by default. Official ESM-2
 # checkpoint includes an argparse.Namespace of model hyperparameters.
 # Allowlist this trusted, verified class rather than disabling safe loading.
 torch.serialization.add_safe_globals([argparse.Namespace])
 model,alphabet=esm.pretrained.load_model_and_alphabet_local(
     str(asset_root/"esm2_t6_8M_UR50D.pt"))
 model=model.to(device).requires_grad_(False).eval()
 checkpoint=torch.load(asset_root/"proteinmpnn_cmlm.ckpt",map_location="cpu",weights_only=False)
 weights=checkpoint["state_dict"]
 e=MPNNEncoder(node_features=128,edge_features=128,hidden_dim=128,
               num_encoder_layers=3,k_neighbors=48,augment_eps=0.,dropout=0.)
 e.load_state_dict({k.removeprefix("model.encoder."):v for k,v in weights.items()
                    if k.startswith("model.encoder.")},strict=True)
 d=MPNNSequenceDecoder(n_vocab=22,d_model=128,n_layers=3,dropout=0.,
                 random_decoding_order=True,nar=True,crf=False)
 d.load_state_dict({k.removeprefix("model.decoder."):v for k,v in weights.items()
                    if k.startswith("model.decoder.")},strict=True)
 e=e.to(device).eval().requires_grad_(False)
 d=d.to(device).eval().requires_grad_(False)
 return model,alphabet,e,d


def cache_cmlm(examples,encoder,decoder,device,output,stop_at):
 # Feature cache is derived ONLY from FIT data. Binder AA unknown in
 # pretrained CMLM decoder; structural coordinates are known for inverse folding.
 result=[];t=time.monotonic()
 for i,row in enumerate(examples):
  if time.monotonic()>=stop_at-120:
   print("CMLM_CACHE_INTERRUPTED_BUDGET",i,flush=True)
   break
  nt=row["target_n"];nb=row["binder_n"]
  x=torch.cat((row["target_coords"],row["binder_coords"])).unsqueeze(0).to(device)
  mask=torch.ones((1,nt+nb),device=device)
  rid=torch.cat((torch.arange(nt,device=device),
             torch.arange(nb,device=device)+nt+100)).unsqueeze(0)
  chains=torch.cat((torch.ones(nt,device=device),
           torch.full((nb,),2,device=device))).unsqueeze(0)
  previous=torch.ones((1,nt+nb),device=device,dtype=torch.long)
  previous[0,:nt]=torch.tensor([CMLM_AA.index(a)+2 for a in row["target_seq"]],
                              device=device,dtype=torch.long)
  out=encoder(x,mask,residue_idx=rid,chain_idx=chains)
  logits,feats=decoder(prev_tokens=previous,memory=out,memory_mask=mask)
  prior=logits[0,nt:,2:22][:,CMLM_ORDER]
  prior=F.log_softmax(prior,dim=-1).cpu().to(torch.float32)
  features=out["node_feats"][0]
  result.append({"id":row["id"],"prior":prior,
      "target_h":features[:nt].cpu().to(torch.float16),
      "binder_h":features[nt:].cpu().to(torch.float16)})
  if (i+1)%80==0:
   print(json.dumps({"phase":"frozen_pretrained_cache","done":i+1,"total":len(examples),
      "elapsed_sec":round(time.monotonic()-t,1)}),flush=True)
 if len(result)!=len(examples):
  raise RuntimeError("Unable to cache all FIT examples within budget; refuse truncated training")
 torch.save({"cmlm":result,"fit_count":len(result),
             "pretrained_cmlm_strict":True,"target_only_prior":True},output)
 print("CMLM_CACHE_COMPLETE",len(result),"SECONDS",round(time.monotonic()-t,1),flush=True)
 return result
