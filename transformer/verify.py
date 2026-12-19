"""Independent dense and cached CPU comparisons with the trained PyTorch decoder."""
import argparse
from hashlib import sha256
import json
import math
import sys

import numpy as np

from inference import HERE,Model,verified,T,D,H,L
from tokens import V,PAD,BOS


def nll(logits,labels):
    a=logits.astype(np.float64)
    z=a-a.max(axis=-1,keepdims=True)
    return float((np.log(np.exp(z).sum(axis=-1))-z[range(len(labels)),labels]).sum()/math.log(2))


def check(ok,tag):
    if not ok:
        raise ValueError(tag)


def verify(folder,emperor=False):
    import torch
    from network import Decoder
    from prepare import OUT
    torch.set_num_threads(1)
    r=verified(folder)
    model=Decoder(r.context)
    with (folder/"direct.rbt").open("rb") as f,torch.no_grad():
        check(f.read(4)==(b"PFN1" if r.context==256 else b"RBT1"),"magic")
        for _,p in sorted(model.named_parameters()):
            data=np.frombuffer(f.read(p.numel()*4),dtype="<f4").copy().reshape(p.shape)
            p.copy_(torch.from_numpy(data))
        check(not f.read(1),"extra")
    rng=np.random.default_rng(1901)
    codec=r.codec
    for sample in [bytes(range(256)),b"",b"\0ab   c \n",b"Once upon a time!",
                   "Kori’s 歌 🐧".encode()]+[rng.bytes(n) for n in range(1,257)]:
        check(codec.decode(codec.encode(sample))==sample,"codec round trip")
    worst=mask=inc=0.
    with torch.no_grad():
        for n in [1,2,7,31,63,89,127,128]+([129,151,191,255,256] if r.context==256 else []):
            seq=rng.integers(V,size=n).tolist()
            seq[0]=BOS
            def torch_out(s):
                return model(torch.tensor([s]))[0].numpy()
            y=torch_out(seq)
            direct=r.forward(seq)
            worst=max(worst,float(abs(direct-y).max()))
            k=(n+1)//2
            partial=seq[:k]+[PAD]*(n-k)
            mask=max(mask,float(abs(torch_out(partial)[:k]-y[:k]).max()),
                     float(abs(r.forward(partial)[:k]-direct[:k]).max()))
            cache=[]
            pieces=[r.forward(seq[:k],cache)]
            if n>k:
                pieces.append(r.forward(seq[k:],cache))
            inc=max(inc,float(abs(np.concatenate(pieces)-direct).max()))
            cache=[]
            incremental=np.concatenate([r.forward([token],cache) for token in seq])
            inc=max(inc,float(abs(incremental-direct).max()))
        seq=torch.tensor([[BOS,5,6,PAD,PAD]])
        check(abs(model.loss(seq).item()-model.loss(seq[:,:3]).item())<1e-5,"padding loss")
    check(max(worst,inc)<.0005 and mask<1e-5,"implementation comparison")
    info=dict(max_logit_error=worst,max_cache_error=inc,max_future_effect=mask,roundtrips=261,
              weights=sha256((folder/"direct.rbt").read_bytes()).hexdigest())
    if emperor:
        sys.path.insert(0,str(HERE.parent/"workshop/english"))
        from choice import Selector
        engine=Selector(HERE.parent/"workshop/out"/("emperor.dll" if sys.platform=="win32" else "emperor.so"))
        for i,prompt in enumerate(["Once","The girl who","One day I found a key",
                                   "A kite","When it rained","A bird and a dog"]):
            if folder.name in ("matched","span","duration"):
                check(r.sample(prompt.encode(),i)==r.sample(prompt.encode(),i,selector=engine.select),
                      "native sampling disagreement")
            else:
                check(r.legacy_four(prompt,i)==r.legacy_four(prompt,i,engine.select),"native sampling disagreement")
        info.update(prompts=6,rank_calls=engine.calls)
    OUT.mkdir(parents=True,exist_ok=True)
    name={HERE:"checks",HERE/"experimental/openings":"opening_checks"}.get(folder,folder.name+"_checks")
    (OUT/(name+".json")).write_text(json.dumps(info,indent=2)+"\n",encoding="ascii",newline="\n")
    print(info)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--emperor",action="store_true")
    args=ap.parse_args()
    verify(HERE,args.emperor)
    verify(HERE/"experimental/openings",args.emperor)
    verify(HERE/"checkpoints/span",args.emperor)
    verify(HERE/"experimental/matched",args.emperor)
    verify(HERE/"checkpoints/duration",args.emperor)
