"""Reproduce the original V65 SAbDab2 VHH FIT/VALIDATION preprocessing.
Requires source_dir/structures/*.cif and source_dir/<split>_metadata.csv.
This utility explicitly excludes the original publisher final TEST.
"""
from __future__ import annotations
import argparse,csv,json,re,collections,hashlib
from pathlib import Path
import torch
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1

AA="ACDEFGHIKLMNPQRSTVWY"
ATOMS=("N","CA","C","O")

def chain_atoms(chain):
    coords=[];sequence=[]
    for res in chain:
        if res.id[0]!=" ":
            continue
        aa=seq1(res.resname,custom_map={"UNK":"X"})
        if aa not in AA or any(atom not in res for atom in ATOMS):
            continue
        x=torch.tensor([res[a].coord.tolist() for a in ATOMS],dtype=torch.float32)
        if not torch.isfinite(x).all():
            continue
        coords.append(x);sequence.append(aa)
    if not coords:
        return None
    return torch.stack(coords),"".join(sequence)

def parse_agchains(row,available):
    field=row["agchains"].strip()
    if field in available:
        return [field]
    names=set(re.split(r"[/,;|\s]+",field))
    return [ch for ch in available if ch in names]

def prepare(source_dir,metadata,out,split):
    if split not in ("fit","validation"):
        raise ValueError("Only FIT or development VALIDATION supported; publisher final TEST excluded")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite processed dataset: {out}")
    metadata_file=source_dir/metadata
    rows=list(csv.DictReader(metadata_file.open(encoding="utf-8",newline="")))
    parser=MMCIFParser(QUIET=True)
    examples=[];reject=collections.Counter()
    for item in rows:
        try:
            structure=next(parser.get_structure(
                "complex",str(source_dir/"structures"/item["cif_file"])).get_models())
            chains={ch.id:ch for ch in structure}
            heavy=item["Hchain"]
            if heavy not in chains:
                reject["missing_heavy"]+=1
                continue
            antigens=[ch for ch in parse_agchains(item,chains) if ch!=heavy]
            if not antigens:
                reject["missing_antigens"]+=1
                continue
            binder=chain_atoms(chains[heavy])
            target=[chain_atoms(chains[ch]) for ch in antigens]
            target=[x for x in target if x is not None]
            if binder is None or not target:
                reject["incomplete_backbone"]+=1
                continue
            bcoords,bseq=binder
            ac=torch.cat([x[0] for x in target])
            aseq="".join(x[1] for x in target)
            if not 70<=len(bseq)<=180 or len(aseq)<20:
                reject["length_bounds"]+=1
                continue
            nearest=torch.cdist(ac[:,1,:],bcoords[:,1,:]).min(1).values
            if len(aseq)>192:
                chosen=nearest.topk(192,largest=False).indices.sort().values
                ac=ac[chosen]
                aseq="".join(aseq[j] for j in chosen.tolist())
            dist=torch.cdist(ac[:,1,:],bcoords[:,1,:])
            contact=dist.min(0).values<=10.0
            if int(contact.sum())<3:
                reject["too_few_contacts"]+=1
                continue
            edges=torch.nonzero(dist<=12.0,as_tuple=False)
            if not edges.numel():
                reject["no_graph_edges"]+=1
                continue
            examples.append({
                "id":item["INSTANCE"],
                "family":item["ab_ag_cluster"],
                "target_coords":ac.contiguous(),
                "binder_coords":bcoords,
                "target_seq":aseq,
                "binder_seq":bseq,
                "contact_mask":contact.bool(),
                "edge_index":edges.T.contiguous().to(torch.int32),
                "target_n":len(aseq),
                "binder_n":len(bseq)})
        except Exception as error:
            reject["parse_"+type(error).__name__]+=1
    if len(examples)<max(25,round(0.7*len(rows))):
        raise RuntimeError("Excessive source filtering; no partial dataset was saved")
    report={
        "source":"SAbDab2 native VHH complexes",
        "split":split,"qualified":len(examples),
        "rejected":dict(reject),
        "metadata_sha256":hashlib.sha256(metadata_file.read_bytes()).hexdigest(),
        "contact_threshold_CA_A":10.0,
        "edge_threshold_CA_A":12.0,
        "original_final_test_used":False}
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"examples":examples,"report":report},out)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("fit","validation"),required=True)
    p.add_argument("--source-dir",type=Path,required=True)
    p.add_argument("--metadata")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    metadata=args.metadata or args.split+"_metadata.csv"
    print(json.dumps(prepare(args.source_dir,metadata,args.out,args.split),indent=2))

if __name__=="__main__":
    main()
