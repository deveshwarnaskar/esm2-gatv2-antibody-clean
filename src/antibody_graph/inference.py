"""Frozen V72 four-checkpoint inference; no retraining or model selection."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import torch
from torch.nn import functional as F
from .foundation import AA,CMLM_AA,CMLM_ORDER,load_pretrained
from .model import GraphESM

CHECKPOINTS={
    "11_no_graph":"v65_repl_no_graph_seed11.pt",
    "23_no_graph":"v65_repl_no_graph_seed23.pt",
    "11_gatv2":"v68_local_frame_gatv2_seed11.pt",
    "23_gatv2":"v68_local_frame_gatv2_seed23.pt",
}

def make_cmlm_features(row,encoder,decoder,device):
    """Antigen sequence visible; native binder sequence NEVER used as input."""
    nt,nb=row["target_n"],row["binder_n"]
    xyz=torch.cat((row["target_coords"],row["binder_coords"]))[None].to(device)
    mask=torch.ones((1,nt+nb),device=device)
    rid=torch.cat((torch.arange(nt,device=device),torch.arange(nb,device=device)+nt+100))[None]
    chains=torch.cat((torch.ones(nt,device=device),torch.full((nb,),2,device=device)))[None]
    prev=torch.ones((1,nt+nb),dtype=torch.long,device=device)
    prev[0,:nt]=torch.tensor([CMLM_AA.index(a)+2 for a in row["target_seq"]],device=device)
    hidden=encoder(xyz,mask,residue_idx=rid,chain_idx=chains)
    logits,_=decoder(prev_tokens=prev,memory=hidden,memory_mask=mask)
    logprior=F.log_softmax(logits[0,nt:,2:22][:,CMLM_ORDER],dim=-1)
    h=hidden["node_feats"][0]
    return {"id":row["id"],"target_h":h[:nt].cpu().float(),
            "binder_h":h[nt:].cpu().float(),"prior":logprior.cpu()}

def blend_logits(predictions):
    """Unmodified selected V72 rule; returns logits for each binder position."""
    b11,b23=predictions["11_no_graph"],predictions["23_no_graph"]
    g11,g23=predictions["11_gatv2"],predictions["23_gatv2"]
    b=(b11+b23)/2
    g=(g11+g23)/2
    disagreement=(b11.argmax(-1)!=b23.argmax(-1))[:,None]
    return {"baseline":b,"gated":b+0.25*disagreement*(g-b),
            "disagreement":disagreement}

def residue_scores(logits,row):
    """Only access native binder labels AFTER producing model predictions."""
    if "binder_seq" not in row or "contact_mask" not in row:
        return None
    native=torch.tensor([AA.index(a) for a in row["binder_seq"]])
    contact=row["contact_mask"].bool()
    if not bool(contact.any()): raise ValueError("No defined contact residues")
    hits=logits.argmax(-1)==native
    return {"full":float(hits.float().mean()),
            "interface":float(hits[contact].float().mean()),
            "contact_nll":float(F.nll_loss(logits[contact].log_softmax(-1),native[contact]))}

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""):
            h.update(b)
    return h.hexdigest()

def load_checkpoints(backbone,alphabet,checkpoint_dir,device):
    expected=json.loads((Path(__file__).resolve().parents[2]/"docs/CHECKPOINT_PROVENANCE.json").read_text())["checkpoints"]
    models={}
    for key,name in CHECKPOINTS.items():
        path=checkpoint_dir/name
        assert path.is_file(),f"Missing trained weights: {path}"
        arm=key.split("_",1)[1];seed=int(key.split("_",1)[0])
        assert sha256(path)==expected[arm+"_"+str(seed)]["sha256"],f"Checksum mismatch {name}"
        saved=torch.load(path,map_location="cpu",weights_only=False)
        assert saved["arm"]==arm and saved["seed"]==seed
        assert saved["steps"]==3740 and saved["complete_epochs"]==4
        if arm=="gatv2":
            assert saved["edge_frame"]=="binder_N_CA_C_SO3_invariant"
        model=GraphESM(backbone,alphabet,arm).eval().to(device)
        missing,extra=model.load_state_dict(saved["trainable"],strict=False)
        assert not extra and all(k.startswith("backbone.") for k in missing)
        model.requires_grad_(False)
        models[key]=model
    return models

def run(args):
    torch.set_num_threads(2)
    device=torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.dataset.name != "validation_fouratom.pt":
        raise ValueError("Archived benchmark CLI only accepts the development VALIDATION; never publisher final TEST")
    data=torch.load(args.dataset,map_location="cpu",weights_only=False)["examples"]
    if not data: raise ValueError("No examples")
    if args.limit is not None: data=data[:args.limit]
    provenance=json.loads((Path(__file__).resolve().parents[2]/"docs/CHECKPOINT_PROVENANCE.json").read_text())
    for name,expected in provenance["pretrained"].items():
        assert sha256(args.assets/name)==expected,f"Pretrained checkpoint mismatch: {name}"
    with torch.no_grad():
        backbone,alphabet,encoder,decoder=load_pretrained(args.assets,device)
        feats=[make_cmlm_features(row,encoder,decoder,device) for row in data]
        del encoder,decoder
        models=load_checkpoints(backbone,alphabet,args.checkpoints,device)
        results=[]
        for i,(row,feat) in enumerate(zip(data,feats)):
            predictions={key:net(row,feat,device).cpu() for key,net in models.items()}
            o=blend_logits(predictions)
            b=o["baseline"];g=o["gated"]
            rec={"id":row["id"],"family":row.get("family"),"n_binder":row["binder_n"],
                 "no_graph":residue_scores(b,row),"gated":residue_scores(g,row),
                 "disagreement_fraction":float(o["disagreement"].float().mean()),
                 "prediction_changed_fraction":float((b.argmax(-1)!=g.argmax(-1)).float().mean())}
            if args.emit_sequences:
                rec["predicted_sequence"]="".join(AA[int(a)] for a in g.argmax(-1))
            results.append(rec)
            if (i+1)%16==0: print(f"INFERENCE_COMPLETED {i+1}/{len(data)}",flush=True)
    report={"status":"FROZEN_V72_INFERENCE_NO_TRAINING","count":len(results),
            "device":str(device),"publisher_final_test_accessed":False,
            "is_measured_binder_affinity":False}
    if all(r["gated"] is not None for r in results):
        for key in ("no_graph","gated"):
            report[key]={metric:sum(r[key][metric] for r in results)/len(results) *
                            (1 if metric=="contact_nll" else 100)
                         for metric in ("full","interface","contact_nll")}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps({"summary":report,"per_complex":results},indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    return report,results

def main():
    p=argparse.ArgumentParser(description="Frozen V72 trained four-model antibody sequence recovery")
    p.add_argument("--assets",type=Path,default=Path("assets/pretrained_public"))
    p.add_argument("--dataset",type=Path,default=Path("data/validation_fouratom.pt"))
    p.add_argument("--checkpoints",type=Path,default=Path("checkpoints"))
    p.add_argument("--limit",type=int)
    p.add_argument("--output",type=Path,default=Path("reports/local_predictions.json"))
    p.add_argument("--emit-sequences",action="store_true")
    p.add_argument("--cpu",action="store_true")
    run(p.parse_args())

if __name__=="__main__":
    main()
