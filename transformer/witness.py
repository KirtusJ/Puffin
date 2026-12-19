"""Independent structured learning probe. No Puffin decoder or text generation here."""
import argparse
import json
from random import Random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from links_data import DEST,save
from inference import HERE


def bits(key):
    if len(key)!=2 or any(not isinstance(v,(int,np.integer)) or not 0<=v<64 for v in key):
        raise ValueError("six-bit fields required")
    return [((v>>i)&1) for v in key for i in range(6)]


def training():
    rng=Random(628)
    keys=[(a,b) for a in range(48) for b in range(48) if (a+b)%5]
    seen=set(keys)
    rows=[]
    for _ in range(2048):
        query=rng.choice(keys)
        while True:
            slot=rng.randrange(2)
            miss=list(query)
            miss[slot]^=1<<rng.randrange(6)
            if tuple(miss) in seen:
                break
        for key in (query,miss):
            rows.append(bits(query)+bits(key))
    return torch.tensor(rows,dtype=torch.float64)


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup=nn.Parameter(torch.zeros(4,dtype=torch.float64))
        self.bias=nn.Parameter(torch.zeros((),dtype=torch.float64))

    def forward(self,x):
        index=(2*x[:,:12]+x[:,12:]).long()
        return self.lookup[index].sum(1)+self.bias


def fit():
    torch.manual_seed(119)
    x=training()
    y=(x[:,:12]==x[:,12:]).all(dim=-1).double()
    flat=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,1),nn.Flatten(0)).double()
    models={"untied":flat,"tied":Tied()}
    for model in models.values():
        opt=torch.optim.Adam(model.parameters(),lr=.05)
        for i in range(800):
            j=torch.randint(len(x),(128,))
            loss=F.binary_cross_entropy_with_logits(model(x[j]),y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
    return models


def cases(pool,n):
    # Four cases with identical per-sign component histograms, ordered differently.
    # Rotate the second fields within a pair to switch a particular witness on or off.
    rng=Random(2421+n)
    novel=pool=="new_ids"
    start,end=(48,64) if novel else (0,48)
    U=[(a,b) for a in range(start,end) for b in range(start,end) if novel or (a+b)%5==0]
    for a,b in rng.sample(U,128):
        v=4 if novel else 6
        def other(x):
            return rng.choice([x^(1<<j) for j in range(v) if (x^(1<<j))<end])
        c,d=other(a),other(b)
        base=[]
        for j in range(n):
            k=(a,d) if j%4<2 else (c,b)
            base.append([*k,1+j%2])
        # Preserve both sign counts and each marginal ID histogram across all four states.
        slots=[(0,2,1),(n-4,n-2,1),(1,3,2),(n-3,n-1,2)]
        order=list(range(n))
        rng.shuffle(order)
        group=[]
        for mask in range(4):
            r=[row[:] for row in base]
            for i,j,s in slots:
                if mask&s:
                    r[i][1],r[j][1]=b,d
            actual=sum(s for s in (1,2) if [a,b,s] in r)
            if actual!=mask:
                raise ValueError("construction")
            group.append(r)
        yield (a,b),group,order


def native(exe,query,group,order):
    scripts=HERE.parent/"integrations/emperor/evidence"
    tmp=DEST/"case.bin"
    for mask,items in enumerate(group):
        rows=[items[j] for j in order]
        tmp.write_bytes(bytes([*query,0,0])+b"".join(bytes(row+[0]) for row in rows))
        report=json.loads(subprocess.check_output(
            [exe,scripts/"update.emp",scripts/"finish.emp",tmp,"4","50000"],timeout=8))
        f=[next((i for i,r in enumerate(rows,1) if r==[*query,s]),0) for s in (1,2)]
        state=bytes([*query,0,0])+b"".join(v.to_bytes(4,"little") for v in [*f,len(rows)+1])
        if report["phase"]!=6 or report["status"] or int(report["value"])!=mask or report["output"]!=state.hex():
            raise ValueError("reference",report)


def test(models,pool,n,exe):
    # Cache each candidate key once. Neither query nor sign is inferred from text.
    results={k+"_"+p:0 for k in models for p in ("sum","max")}
    for j,(query,group,order) in enumerate(cases(pool,n)):
        if exe and j<2:
            native(exe,query,group,order)
        r=np.array(group)
        keys,idx=np.unique(r[:,:,:2].reshape(-1,2),axis=0,return_inverse=True)
        x=torch.tensor([bits(query)+bits(k) for k in keys],dtype=torch.float64)
        for k,m in models.items():
            pred=m(x).sigmoid().numpy()[idx.reshape(4,n)]
            obs=np.stack([pred*(r[:,:,2]==s) for s in (1,2)],axis=-1)
            for name,agg in (("sum",np.sum),("max",np.max)):
                detected=[(agg(seq,axis=1)>.5)@[1,2] for seq in (obs,obs[:,order])]
                if all(np.array_equal(z,np.arange(4)) for z in detected):
                    results[k+"_"+name]+=1
    return results


def boundary(m):
    a,b,c,d=m.lookup.tolist()
    bias=m.bias.item()
    # Largest mismatching logit over all directed pairs of twelve-bit words.
    miss=max((12-i)*max(a,d)+i*max(b,c)+bias for i in range(1,13))
    hit=12*min(a,d)+bias
    if not max(b,c)<max(a,d):
        raise ValueError("worst mismatch need not be one bit")
    if not miss<0<hit:
        raise ValueError("not separated")
    maxbit=int(d>a)
    i,j=(0,1) if b>=c else (1,0)
    q=[maxbit]*11+[i]
    k=[maxbit]*11+[j]
    v=m(torch.tensor([q+k])).sigmoid().item()
    if abs(v-1/(1+np.exp(-miss)))>1e-12:
        raise ValueError("worst case")
    # This is a numerical boundary for this stored model, not a floating-point proof.
    n=int(.5/v)+1
    if not (n-1)*v<=.5<n*v:
        raise ValueError("rounding")
    return dict(table=m.lookup.tolist(),bias=bias,minimum_match_logit=hit,
                maximum_miss_logit=miss,miss_mass=v,first_duplicate_false_positive=n,
                query=q,record=k)


def adverse(model):
    # Separate equality from a possible two-mismatch cue in the four-way tables.
    features=[]
    truth=[]
    for q in [(0,0),(63,63),(5,9),(17,51)]:
        for a in range(64):
            for b in range(64):
                features.append(bits(q)+bits((a,b)))
                truth.append((a,b)==q)
    pred=model(torch.tensor(features))>0
    if not torch.equal(pred,torch.tensor(truth)):
        raise ValueError("independent row counterexample")
    try:
        bits((64,0))
    except ValueError:
        pass
    else:
        raise ValueError("invalid ID alias")
    return len(truth)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--empfold",type=Path)
    args=ap.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    models=fit()
    with torch.no_grad():
        result=dict(adverse_rows=adverse(models["tied"]),groups=128,torch=torch.__version__,boundary=boundary(models["tied"]),
                    scores={},weights={k:{w:t.tolist() for w,t in m.state_dict().items()}
                                        for k,m in models.items()})
        for pool in ("new_pairs","new_ids"):
            for n in (12,120,512):
                key=f"{pool}_{n}"
                state=test(models,pool,n,args.empfold)
                print(key,state,flush=True)
                result["scores"][key]=state
        print(result["boundary"])
        save(DEST/"witness.json",result)


if __name__=="__main__":
    main()
