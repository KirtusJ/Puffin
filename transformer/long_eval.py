"""Paired per-document measurements, with no retrieval, fine-tuning or filtering."""
from collections import Counter
from hashlib import sha256
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from inference import BOS,PAD,verified
from long_data import HERE,DEST,SPAN,docs,save
from long_fit import score
from rolling import reader

MODELS=HERE/"experimental/longform"
EVIDENCE=HERE/"evidence/longform"


def paired(v):
    arr=np.array(v,dtype=float)
    if not len(arr):
        return None
    rng=np.random.default_rng(315)
    draws=rng.choice(arr,size=(5000,len(arr))).mean(1)
    return [float(arr.mean()),*np.quantile(draws,[.025,.975]).tolist()]


def dataset():
    stored=json.loads((EVIDENCE/"sources.json").read_bytes())
    cohort=docs()
    codec=verified(SPAN).codec
    if set(cohort)!={"spectator","bacon","stories"}:
        raise ValueError("groups")
    for k,part in cohort.items():
        if [[d["key"],sha256(codec.decode(d["ids"])).hexdigest(),len(d["ids"])] for d in part]!=stored["docs"][k]:
            raise ValueError("altered material")
    return cohort


def cases(part):
    # For the first scored target at index 897, the query is at 896.
    # Retain positions 640..896, i.e. 257 visible tokens, even for the first target.
    rows=[([BOS]+d["ids"][:1024],d["key"]) for d in part if len(d["ids"])>=1024]
    if len(rows)<2:
        raise ValueError("not enough foreign controls")
    for i,(row,key) in enumerate(rows):
        early=row[1:640]
        changes={"intact":row,"rotate":[BOS]+early[213:]+early[:213]+row[640:],
                 "foreign":[BOS]+rows[(i+1)%len(rows)][0][1:640]+row[640:]}
        # Reverse complete paragraphs, keeping the final partial paragraph and separators.
        ends=[j+2 for j in range(len(early)-1) if early[j:j+2]==[10,10]]
        if len(ends)>=2:
            parts=[early[a:b] for a,b in zip([0]+ends,ends)]
            changes["paragraphs"]=[BOS]+sum(parts[::-1],[])+row[ends[-1]+1:]
        for label,x in changes.items():
            if x[640:]!=row[640:] or (label!="foreign" and Counter(x)!=Counter(row)):
                raise ValueError("bad prefix control")
        yield key,changes


def loss(m,batch,rule):
    s=torch.tensor(batch,dtype=torch.long)
    x=s[:,:-1]
    z=m(x) if rule=="span" else score(m,x,rule)
    bits=F.cross_entropy(z.transpose(1,2),s[:,1:],reduction="none",ignore_index=PAD)/math.log(2)
    if not torch.isfinite(bits).all():
        raise ValueError("nonfinite loss")
    return bits.double().numpy()


def tail(models,part):
    items=list(cases(part))
    result={k:{} for k,_ in items}
    for label,rule in (("long","long"),("local","local"),("ablate","local")):
        rows=[(k,what,row) for k,changes in items for what,row in changes.items()
              if what=="intact" or label=="long"]
        m=models["long" if label=="ablate" else label]
        for i in range(0,len(rows),4):
            batch=rows[i:i+4]
            bits=loss(m,[x[2] for x in batch],rule)[:,-128:].mean(1)
            for (k,what,_),cost in zip(batch,bits):
                result[k][what if label=="long" else label]=float(cost)
    return dict(rows=result,summary={c:paired([r[c]-r["intact"] for r in result.values() if c in r])
                for c in ("rotate","foreign","local","ablate","paragraphs")},
                n=len(items),n_paragraphs=sum("paragraphs" in r for r in result.values()))


def whole(m,rule,part,story=False):
    width=256 if story or rule=="span" else 1024
    carry=0 if width==256 else 256
    rows=[]
    for j,d in enumerate(part):
        seq=[BOS]+d["ids"]
        first=0
        while first<len(seq)-1:
            skip=carry if first else 0
            start=first-skip
            row=seq[start:start+width+1]
            rows.append((j,row+[PAD]*(width+1-len(row)),skip,len(row)-1))
            first=start+len(row)-1
    totals=np.zeros(len(part))
    counts=np.zeros(len(part),dtype=int)
    size=4096//width
    for i in range(0,len(rows),size):
        b=rows[i:i+size]
        vals=loss(m,[item[1] for item in b],rule)
        for (j,_,skip,n),v in zip(b,vals):
            totals[j]+=v[skip:n].sum()
            counts[j]+=n-skip
    if list(counts)!=[len(d["ids"]) for d in part]:
        raise ValueError("coverage")
    return totals/counts


def compare(part,models,story=False):
    scores={name:whole(m,name if name in ("local","long") else "span",part,story)
            for name,m in models.items()}
    deltas=[("local","long"),("span","long")]
    if "guided" in models:
        deltas.extend([("random","guided"),("span","guided")])
    return dict(keys=[d["key"] for d in part],means={k:float(x.mean()) for k,x in scores.items()},
                costs={k:x.tolist() for k,x in scores.items()},
                gaps={a+"-"+b:paired(scores[a]-scores[b]) for a,b in deltas})


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    data=dataset()
    models={k:reader(MODELS/k,explicit_mask=True) for k in ("local","long")}
    models["span"]=reader(SPAN)
    result={}
    for name,part in data.items():
        result[name]={}
        if name!="stories":
            r=tail(models,part)
            result[name]["tail"]=r
            print(name,r["n"],r["n_paragraphs"],r["summary"],flush=True)
        group=dict(models)
        if name=="stories":
            for k in ("guided","random"):
                group[k]=reader(DEST/"lesson"/k)
        r=compare(part,group,name=="stories")
        result[name]["whole"]=r
        print(name,r["means"],r["gaps"],flush=True)
        save(DEST/"results.json",result)


if __name__=="__main__":
    main()
