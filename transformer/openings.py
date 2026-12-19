"""Single follow-up arm specified in OPENINGS.md. Leaves base files intact."""
from hashlib import sha256
import json
from math import cos,pi
import random
import shutil

import numpy as np
from inference import HERE,verified
from prepare import OUT,CTX,SEED,documents
from tokens import BOS,EOS,PAD

ALT=OUT/"aligned"


def train():
    import torch
    from train import inputs,THREADS,BATCH
    from network import fresh
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    ALT.mkdir(exist_ok=True)
    meta=json.loads((OUT/"windows.json").read_bytes())
    x=inputs("train",meta["train"])[:12288].clone()
    rng=random.Random(SEED)
    docs,_,_=documents()
    rng.shuffle(docs)
    original=verified(HERE)
    for i,doc in enumerate(docs[:9216]):
        s=[BOS,*original.codec.encode(doc),EOS][:CTX+1]
        x[i,:len(s)]=torch.tensor(s)
        x[i,len(s):]=PAD
    del docs
    model=fresh()
    with (HERE/"direct.rbt").open("rb") as f,torch.no_grad():
        if f.read(4)!=b"RBT1":
            raise ValueError("model version")
        for _,p in sorted(model.named_parameters()):
            v=np.frombuffer(f.read(p.numel()*4),dtype="<f4").copy().reshape(p.shape)
            p.copy_(torch.from_numpy(v))
    log=dict(bos=int((x[:,0]==BOS).sum()),eos=int((x[:,1:]==EOS).sum()),
             targets=int((x[:,1:]!=PAD).sum()),windows=len(x),steps=len(x)//BATCH,loss_bits=[])
    print(log,flush=True)
    perm=list(range(len(x)))
    random.Random(912).shuffle(perm)
    opt=torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim==n],
                                 weight_decay=0.1 if n==2 else 0.0) for n in (1,2)],betas=(.9,.95))
    for i,b in enumerate(x[perm].split(BATCH),1):
        lr=0.0005*min(1,i/48)*(.12+.88*(1+cos(pi*max(0,(i-48)/(log["steps"]-48))))/2)
        for g in opt.param_groups:
            g["lr"]=lr
        opt.zero_grad(set_to_none=True)
        loss=model.loss(b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if i%128==0:
            score=loss.item()/np.log(2)
            print(i,score,flush=True)
            log["loss_bits"].append(float(score))
    model.save(ALT/"direct.rbt")
    shutil.copyfile(HERE/"pairs.json",ALT/"pairs.json")
    info=json.loads((HERE/"manifest.json").read_bytes())
    info["direct.rbt"]=sha256((ALT/"direct.rbt").read_bytes()).hexdigest()
    log["checkpoint"]=info["direct.rbt"]
    (ALT/"manifest.json").write_text(json.dumps(info),encoding="ascii")
    (ALT/"fit.json").write_text(json.dumps(log,indent=2)+"\n",encoding="ascii",newline="\n")


if __name__=="__main__":
    train()
