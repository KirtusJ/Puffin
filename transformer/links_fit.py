"""Matched CPU continuation training with candidate supervision only at the final position."""
from hashlib import sha256
import json
import math
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from distill import prune,stream
from links_data import DEST,load,save
from recall_fit import SPAN
from rolling import reader
from span import optimizer
from student import Student
from tokens import PAD

ARMS=("ordinary","observed","aligned","permuted")


def start(ref,raw=None):
    m=prune(reader(SPAN))
    data=raw if raw is not None else b"".join(w.tobytes() for w in
        [v for b in ref.blocks for v in b]+[ref.gain,ref.pos,ref.words])
    if raw is None and sha256(data).hexdigest()!=ref.weights_sha256:
        raise ValueError("initialization")
    offset=0
    with torch.no_grad():
        for _,p in sorted(m.named_parameters()):
            w=np.frombuffer(data,dtype="<f4",count=p.numel(),offset=offset)
            p.copy_(torch.from_numpy(w.copy().reshape(p.shape)))
            offset+=p.numel()*4
    if stream(m)!=data:
        raise ValueError("serialization")
    return m


def batch(rows):
    width=max(len(r["ids"]) for r in rows)
    x=torch.full((len(rows),width+1),PAD,dtype=torch.long)
    pairs=torch.tensor([r["candidates"] for r in rows])
    target=torch.tensor([r["target"] for r in rows])
    for i,r in enumerate(rows):
        x[i,:len(r["ids"])+1]=torch.tensor(r["ids"]+[r["candidates"][r["target"]]])
    last=(torch.arange(len(rows)),torch.tensor([len(r["ids"])-1 for r in rows]))
    return x,last,pairs,target


def controls(t,data):
    # Match the mean entropy of the blended target, using one fixed error probability.
    hard=torch.tensor([1-r["target"] for r in data],dtype=torch.float64)
    mixed=(hard+t.double())/2
    def entropy(p):
        return -(torch.special.xlogy(p,p)+torch.special.xlogy(1-p,1-p)).mean().item()
    goal=entropy(mixed)
    lo,hi=0.,.5
    for _ in range(48):
        mid=(lo+hi)/2
        if entropy(torch.tensor([mid],dtype=torch.float64))<goal:
            lo=mid
        else:
            hi=mid
    smooth=(hard*(1-2*hi)+hi).float()
    # A stronger control keeps the full distribution conditional on the correct side.
    rng=Random(1233)
    perm=list(range(len(data)))
    for side in (0,1):
        group=[j for j,row in enumerate(data) if row["target"]==side]
        src=group.copy()
        rng.shuffle(src)
        for i,k in zip(group,src):
            perm[i]=k
    return smooth,mixed[perm].float(),dict(label_error=hi,entropy_nats=goal,
                                           unchanged=sum(i==j for i,j in enumerate(perm)))


def train(extra=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(514)
    data=load("fit")
    teacher=json.loads((DEST/"teacher.json").read_bytes())
    if teacher["fit"]!=sha256((DEST/"fit.json").read_bytes()).hexdigest():
        raise ValueError("misaligned teacher")
    t=torch.tensor(teacher["p_first"],dtype=torch.float32)
    if len(data)!=512 or t.shape!=(512,) or not ((t>=0)&(t<=1)).all():
        raise ValueError("teacher labels")
    perm=list(range(len(data)))
    Random(545).shuffle(perm)
    noisy=t[perm]
    arms=("smoothed","within") if extra else ARMS
    smooth,within,details=controls(t,data)
    ref=Student("mixed")
    models={k:start(ref) for k in arms}
    opt={k:optimizer(m) for k,m in models.items()}
    rng=Random(994)
    trace=[]
    steps=0
    for epoch in range(4):
        order=list(range(len(data)))
        rng.shuffle(order)
        losses={k:[0.,0.] for k in arms}
        for off in range(0,len(order),8):
            idx=order[off:off+8]
            x,last,pairs,y=batch([data[i] for i in idx])
            h=(1-y).float()
            q={"observed":h,"aligned":(h+t[idx])/2,"permuted":(h+noisy[idx])/2}
            q.update(smoothed=smooth[idx],within=within[idx])
            lr=.00015*min(1,(steps+1)/16)*(.55+.45*math.cos(math.pi*steps/256))
            for k,m in models.items():
                for group in opt[k].param_groups:
                    group["lr"]=lr
                opt[k].zero_grad(set_to_none=True)
                scores=m(x[:,:-1])
                lm=F.cross_entropy(scores.flatten(0,1),x[:,1:].reshape(-1),ignore_index=PAD)
                logits=scores[last].gather(1,pairs)
                aux=F.binary_cross_entropy_with_logits(logits[:,0]-logits[:,1],q.get(k,h))
                loss=lm if k=="ordinary" else lm+.1*aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt[k].step()
                losses[k][0]+=lm.item()/64
                losses[k][1]+=aux.item()/64
            steps+=1
        print(epoch,losses,flush=True)
        trace.append(losses)
    digests={}
    for k,m in models.items():
        raw=stream(m)
        (DEST/(k+".f32")).write_bytes(raw)
        digests[k]=sha256(raw).hexdigest()
    if extra:
        save(DEST/"controls.json",details)
    save(DEST/("control_trace.json" if extra else "fit_trace.json"),dict(torch=torch.__version__,initial=ref.weights_sha256,
        digests=digests,teacher=sha256((DEST/"teacher.json").read_bytes()).hexdigest(),
        epochs_lm_aux_nats=trace,steps=steps,tokens_per_pass=sum(len(r["ids"]) for r in data),
        teacher_forced_accuracy_fit=float(((t<.5)==torch.tensor([r["target"] for r in data])).float().mean())))


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--controls",action="store_true")
    train(ap.parse_args().controls)
