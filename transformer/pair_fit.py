"""One full pass under each order. No teacher calls or additional parameters."""
from copy import deepcopy
import math
from pathlib import Path
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from long_fit import payload
from pair_data import BASE,SPAN,BOS,PAD,GAP,LEN,material,save
from rolling import reader
from span import optimizer

SEEDS=(31,73,119)
ARMS=("ordinary","reciprocal")


def hybrid(x,cuts,gap):
    # Dimension one indexes the two stories in each pair.
    end=int(cuts.max())+gap+LEN
    if end>x.size(2):
        raise ValueError("insufficient window")
    short=x[:,:,:end]
    mask=torch.arange(end)[None,None,:]<cuts[:,None,None]
    return torch.where(mask,short.flip(1),short).flatten(0,1)


def region(losses,cuts,gap):
    cols=(cuts+gap-1).repeat_interleave(2)[:,None]+torch.arange(LEN)
    return losses.gather(1,cols).mean(1)


def costs(m,b):
    logits=m(b[:,:-1])
    return F.cross_entropy(logits.flatten(0,1),b[:,1:].reshape(-1),ignore_index=PAD,
                           reduction="none").reshape(len(b),-1)


def step(m,opt,x,cuts,extra,lr):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"]=lr
    rows=x.flatten(0,1)
    losses=costs(m,rows)
    count=int((rows[:,1:]!=PAD).sum())
    nll=losses.sum()/count
    loss=nll
    penalty=0.
    if extra:
        adverse=costs(m,hybrid(x,cuts,GAP))
        gap=region(adverse,cuts,GAP)-region(losses,cuts,GAP)
        hinge=F.softplus(-6*gap).mean()
        loss=loss+.08*hinge
        penalty=hinge.detach().item()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return np.array([nll.detach().item()*count/math.log(2),count,penalty])


def freeze(m,folder):
    folder.mkdir(exist_ok=True,parents=True)
    raw=b"PFN1"+payload(m)
    pairs=(SPAN/"pairs.json").read_bytes()
    (folder/"direct.rbt").write_bytes(raw)
    (folder/"pairs.json").write_bytes(pairs)
    meta={"architecture":[1280,128,4,4,256],"direct.rbt":sha256(raw).hexdigest(),
          "pairs.json":sha256(pairs).hexdigest()}
    save(folder/"manifest.json",meta)
    return meta["direct.rbt"]


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(23)
    x,cuts=map(torch.from_numpy,material("train"))
    if x.shape!=(768,2,257) or not torch.all(x[:,:,0]==BOS):
        raise ValueError("cohort")
    base=reader(SPAN).train()
    params=sum(p.numel() for p in base.parameters())
    if params!=853120:
        raise ValueError("parameter change")
    trace=dict(parameters=params,source=sha256((SPAN/"direct.rbt").read_bytes()).hexdigest(),
               torch=torch.__version__,threads=3,orders={})
    for seed in SEEDS:
        groups=np.random.default_rng(seed).permutation(len(x)).reshape(-1,4)
        models={a:deepcopy(base) for a in ARMS}
        opt={a:optimizer(models[a]) for a in ARMS}
        runs={a:dict(elapsed=0.,loss=[]) for a in ARMS}
        stats={a:np.zeros(3) for a in ARMS}
        for i,idx in enumerate(groups):
            batch,cut=x[idx],cuts[idx]
            lr=.00018*min(1.,(i+1)/16)*(.55+.45*math.cos(math.pi*i/len(groups)))
            for a in (ARMS if i%2==0 else ARMS[::-1]):
                t=perf_counter()
                stats[a]+=step(models[a],opt[a],batch,cut,a=="reciprocal",lr)
                runs[a]["elapsed"]+=perf_counter()-t
            if i%48==47:
                for a,(s,n,h) in stats.items():
                    runs[a]["loss"].append(dict(step=i+1,bits=s/n,targets=int(n),penalty=h/48))
                    stats[a].fill(0)
                print(seed,i+1,[(a,round(r["elapsed"],2),round(r["loss"][-1]["bits"],5))
                               for a,r in runs.items()],flush=True)
        for a,m in models.items():
            runs[a]["sha256"]=freeze(m,BASE/str(seed)/a)
        trace["orders"][str(seed)]=runs
        save(BASE/"fit.json",trace)


if __name__=="__main__":
    main()
