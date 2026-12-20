"""Post-hoc challenge to the second-half score. Refresh context every 16 targets."""
import argparse
from hashlib import sha256
import json

import numpy as np
import torch

from context_test import paired, validation
from inference import HERE,verified
from network import Decoder
from tokens import BOS
from windows import RUN, save


def reader(path,*,explicit_mask=False):
    r=verified(path)
    if r.segment and not explicit_mask:
        raise ValueError("segmented checkpoint needs an explicit attention rule")
    model=Decoder(r.context)
    src=(path/"direct.rbt").read_bytes()
    offset=4
    with torch.no_grad():
        for key,p in sorted(model.named_parameters()):
            f=np.frombuffer(src,dtype="<f4",count=p.numel(),offset=offset)
            p.copy_(torch.from_numpy(f.copy().reshape(p.shape)))
            offset+=p.numel()*4
    if offset!=len(src):
        raise ValueError("extent")
    return model.eval()


@torch.no_grad()
def bits(model, rows):
    total=[]
    for batch in rows.split(12):
        x=model(batch[:,:-1])[:,-16:]
        prob=torch.log_softmax(x.double(),dim=-1)
        cost=-prob.gather(2,batch[:,-16:,None]).squeeze(-1).sum(dim=1)/np.log(2)
        total.extend(cost.tolist())
    return np.array(total)


@torch.no_grad()
def run(replication=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    location=HERE/"checkpoints/span" if not replication else HERE/"checkpoints/duration"
    evidence=HERE/"evidence"/("duration" if replication else "span")
    short=reader(HERE/"experimental/matched")
    long=reader(location)
    codec=verified(location).codec
    ids=[s[:256] for d in validation(replication) if len(s:=codec.encode(d))>=256][:512]
    cohort=json.loads((evidence/"results.json").read_bytes())
    if sha256(np.array(ids,dtype="<u2").tobytes()).hexdigest()!=cohort["tokens_sha256"]:
        raise ValueError("not the same held-out cohort")
    y=torch.tensor(ids)
    s=torch.cat([torch.full((len(y),1),BOS),y],1)
    # Every label is scored once. Each short-window segment retains 113 to 128
    # preceding tokens. Long context grows continuously. The models are frozen.
    chunks=torch.stack([y[:,i-113:i+16] for i in range(128,256,16)],dim=1)
    costs=bits(short,chunks.flatten(0,1)).reshape(len(ids),8)
    same=bits(long,chunks.flatten(0,1)).reshape(len(ids),8)
    whole=[]
    for b in s.split(8):
        logp=torch.log_softmax(long(b[:,:-1])[:,128:].double(),dim=-1)
        ll=-logp.gather(2,b[:,129:,None]).squeeze(-1)/np.log(2)
        whole.append(ll.reshape(len(b),8,16).sum(-1).numpy())
    whole=np.concatenate(whole)
    sizes=np.array([[len(codec.decode(row[i:i+16])) for i in range(128,256,16)] for row in ids])
    out=dict(documents=len(ids),bytes=int(sizes.sum()))
    for key,x in (("control",costs),("reset",same),("full",whole)):
        out[key]=float(x.sum()/sizes.sum())
        out[key+"_by_block"]=(x.sum(0)/sizes.sum(0)).tolist()
        a=cohort["stories"]["last"]["long" if key=="reset" else key]
        if abs(out[key+"_by_block"][-1]-a)>1e-5:
            raise ValueError("last-block implementation discrepancy")
        if key!="full":
            out[key+"_minus_full"]=paired((x-whole).sum(1),sizes.sum(1))
    if abs(out["full"]-cohort["stories"]["later"]["full"])>1e-5:
        raise ValueError("second-half implementation discrepancy")
    folder=RUN/"duration" if replication else RUN
    folder.mkdir(exist_ok=True,parents=True)
    save(folder/"rolling.json",out)
    print(out["control"],out["reset"],out["full"],out["control_minus_full"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--duration",action="store_true")
    run(ap.parse_args().duration)
