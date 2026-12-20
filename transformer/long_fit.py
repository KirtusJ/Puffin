"""Matched continued pretraining. An attention barrier is the only treatment."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from long_data import DEST,SPAN,save
from rolling import reader
from span import optimizer
from tokens import PAD

ARMS=("local","long")
HEADERS={"local":b"PFNB","long":b"PFNL"}


def build():
    model=reader(SPAN).train().requires_grad_(True)
    with torch.no_grad():
        model.pos=torch.nn.Parameter(torch.cat([model.pos,model.pos[128:].repeat(6,1)]))
    return model


def score(m,x,arm):
    b,t=x.shape
    z=m.words(x)+m.pos[:t]
    if arm=="local":
        if t%256:
            raise ValueError("expected full segments")
        z=z.reshape(-1,256,z.size(-1))
    elif arm!="long":
        raise ValueError("unknown treatment")
    for block in m.layers:
        z=block(z)
    return F.linear(m.norm(z.reshape(b,t,-1)),m.words.weight)


def payload(m):
    return b"".join(p.detach().numpy().astype("<f4").tobytes() for k,p in sorted(m.named_parameters()))


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(502)
    sources=json.loads((DEST/"sources.json").read_bytes())
    def rows(name,n):
        x=np.load(DEST/(name+".npy"),allow_pickle=False)
        if x.shape!=(768,n) or sha256(x.tobytes()).hexdigest()!=sources[name]:
            raise ValueError("input data",name)
        return torch.from_numpy(x.astype(np.int64))
    essays,stories=rows("essay",1025),rows("story",257)
    base=build()
    models={k:deepcopy(base) for k in ARMS}
    opts={k:optimizer(model) for k,model in models.items()}
    initial=sha256(payload(base)).hexdigest()
    with torch.no_grad():
        x=essays[:1,:-1].clone()
        alt=x.clone()
        alt[:,:256]=(alt[:,:256]+11)%1280
        for k,m in models.items():
            if sha256(payload(m)).hexdigest()!=initial:
                raise ValueError("initial weights")
            a,b=score(m,x,k),score(m,alt,k)
            if torch.equal(a[:,256:],b[:,256:])!=(k=="local"):
                raise ValueError("barrier",k)
            if not torch.equal(a,m(x)) and k=="long":
                raise ValueError("training path")
    trace=dict(initial=initial,torch=torch.__version__,seed=502,threads=3,steps=384,
        parameters=sum(p.numel() for p in base.parameters()),essay_targets=768*1024,
        story_targets=int((stories[:,1:]!=PAD).sum()),trajectory=[],sha256={})
    t=perf_counter()
    stats={k:np.zeros(4) for k in ARMS}
    for i in range(384):
        e=essays[2*i:2*i+2]
        s=stories[2*i:2*i+2]
        lr=.00025*min(1,(i+1)/24)*(.55+.45*math.cos(math.pi*i/384))
        for k in (ARMS if i%2==0 else ARMS[::-1]):
            m,opt=models[k],opts[k]
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"]=lr
            for j,(batch,weight) in enumerate(((e,.75),(s,.25))):
                y=batch[:,1:].reshape(-1)
                logits=score(m,batch[:,:-1],k)
                loss=F.cross_entropy(logits.flatten(0,1),y,ignore_index=PAD)
                (weight*loss).backward()
                n=int((y!=PAD).sum())
                stats[k][j]+=loss.item()*n/math.log(2)
                stats[k][j+2]+=n
            torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
            opt.step()
        if i%32==31 or i==0:
            entry=dict(step=i+1,**{k:(r[:2]/r[2:]).tolist() for k,r in stats.items()})
            trace["trajectory"].append(entry)
            print(round(perf_counter()-t,1),entry,flush=True)
            for v in stats.values():
                v.fill(0)
    for k,m in models.items():
        raw=HEADERS[k]+payload(m)
        p=DEST/k
        p.mkdir(exist_ok=True)
        pairs=(SPAN/"pairs.json").read_bytes()
        (p/"direct.rbt").write_bytes(raw)
        (p/"pairs.json").write_bytes(pairs)
        trace["sha256"][k]=sha256(raw).hexdigest()
        save(p/"manifest.json",{"architecture":[1280,128,4,4,1024],"direct.rbt":trace["sha256"][k],
                                "pairs.json":sha256(pairs).hexdigest()})
    save(DEST/"fit.json",trace)


if __name__=="__main__":
    main()
