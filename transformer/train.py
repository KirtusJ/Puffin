"""Fit one shuffled window per story with a fixed update schedule."""
import json
import math
import time
from hashlib import sha256

import numpy as np
import torch

from network import fresh,SEED,CTX
from prepare import OUT,PAD

BATCH=16
PEAK=0.002
THREADS=3


def inputs(name,info):
    raw=np.load(OUT/(name+".npy"),allow_pickle=False)
    if raw.shape!=(info["stories"],CTX+1) or sha256(raw.tobytes()).hexdigest()!=info["array_sha256"]:
        raise ValueError("windows differ")
    return torch.from_numpy(raw.astype("int64"))


@torch.no_grad()
def loss(model,sample):
    cost=sum(model.loss(b,"sum").item() for b in sample.split(BATCH))
    return cost/(sample[:,1:]!=PAD).sum().item()/math.log(2)


def train():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    info=json.loads((OUT/"windows.json").read_bytes())
    train=inputs("train",info["train"])
    dev=inputs("dev",info["dev"])[:256]
    model=fresh()
    opt=torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim==ndim],
                                 weight_decay=0.1 if ndim==2 else 0.0) for ndim in [1,2]],
                          lr=PEAK,betas=(0.9,0.95))
    steps=math.ceil(len(train)/BATCH)
    best=loss(model,dev)
    log=dict(torch=torch.__version__,seed=SEED,parameters=sum(p.numel() for p in model.parameters()),
             steps=steps,batch=BATCH,dev_documents=len(dev),initial_bits=best,checks=[])
    print(log,flush=True)
    start=time.monotonic()
    for i,b in enumerate(train.split(BATCH),1):
        x=max(0,(i-140)/(steps-140))
        lr=PEAK*min(i/140,1)*(0.12+0.88*(1+math.cos(math.pi*x))/2)
        for group in opt.param_groups:
            group["lr"]=lr
        opt.zero_grad(set_to_none=True)
        value=model.loss(b)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if i%100==0 or i in (10,50,steps):
            print(i,round(value.item()/math.log(2),4),"bits last batch",
                  round(time.monotonic()-start,1),"s",flush=True)
        if i%400==0 or i in (100,steps):
            bits=loss(model,dev)
            log["checks"].append(dict(step=i,bits=bits))
            if bits<best:
                best=bits
                model.save(OUT/"direct.rbt")
                log["selected"]=i
            print("dev",i,bits,flush=True)
            (OUT/"fit.json").write_text(json.dumps(log,indent=2)+"\n",encoding="ascii",newline="\n")


if __name__=="__main__":
    train()
