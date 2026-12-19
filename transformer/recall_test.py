"""Unfiltered retrieval, text loss and generation. Run after transfer_books.py."""
import json
from random import Random

import numpy as np
import torch

from context_test import paired
from inference import HERE, verified
from recall_fit import RUN, SPAN, pool, vocabulary
from rolling import reader
from tokens import BOS
from transfer_books import BOOKS, work
from windows import save

PATHS = {"span":SPAN, **{k:HERE/"experimental"/k for k in ("natural","association")}}


def swaps(vocab, length, parity, seed):
    rng = Random(seed)
    rows, labels, rivals = [], [], []
    for _ in range(128):
        base = rng.sample(vocab,length)
        i,j = rng.sample(range(parity, min(length-1,46),2),2)
        other = base.copy()
        other[i+1],other[j+1] = base[j+1],base[i+1]
        for k,l in ((i,j),(j,i)):
            for x in (base,other):
                question = [BOS,*x,base[k]]
                if question[question.index(question[-1])+1] != x[k+1]:
                    raise ValueError("oracle")
                rows.append(question)
                labels.append(x[k+1])
                rivals.append(x[l+1])
            if length>128 and rows[-2][-128:]!=rows[-1][-128:]:
                raise ValueError("visible change")
    return torch.tensor(rows),torch.tensor(labels),torch.tensor(rivals)


def recall(m, data):
    x,y,z = data
    p = torch.cat([m(row)[:,-1].clone() for row in x.split(12)])
    if not p.isfinite().all():
        raise ValueError("nonfinite prediction")
    gap = p[torch.arange(len(y)),y]-p[torch.arange(len(y)),z]
    def counts(t):
        return dict(correct=t.sum().item(),pairs=t.view(-1,2).all(1).sum().item(),
                    complete=t.view(-1,4).all(1).sum().item())
    return dict(tests=len(y),top=counts(p.argmax(-1)==y),forced=counts(gap>0),
                mean_gap_bits=float(gap.mean()/np.log(2)))


def text_loss(models,codec,rows,boot=False):
    sizes=np.array([len(codec.decode(r)) for r in rows])
    batch=torch.tensor([[BOS]+r for r in rows])
    totals={}
    for name,m in models.items():
        parts=[]
        for x in batch.split(8):
            lp=torch.log_softmax(m(x[:,:-1]).double(),dim=-1)
            parts.append(-lp.gather(2,x[:,1:,None]).sum((1,2)).numpy()/np.log(2))
        totals[name]=np.concatenate(parts)
        if not np.isfinite(totals[name]).all():
            raise ValueError("nonfinite loss")
    result=dict(rows=len(rows),bytes=int(sizes.sum()),
                bpb={k:float(t.sum()/sizes.sum()) for k,t in totals.items()})
    if boot:
        result["reduction"]= {k+"-association":paired(t-totals["association"],sizes)
                               for k,t in totals.items() if k!="association"}
        result["reduction"]["span-natural"]=paired(totals["span"]-totals["natural"],sizes)
    return result


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    models={k:reader(p) for k,p in PATHS.items()}
    codec=verified(SPAN).codec
    for p in PATHS.values():
        if (p/"pairs.json").read_bytes()!=(SPAN/"pairs.json").read_bytes():
            raise ValueError("tokenizer mismatch")
    probes={}
    for n,vocab in enumerate(vocabulary()):
        for length,parity in [(32,0),(176,0),(176,1)]:
            data=swaps(vocab,length,parity,29001+1000*n+length+parity)
            key=f"{('seen','withheld')[n]}-{length}-{parity}"
            probes[key]={k:recall(m,data) for k,m in models.items()}
            print(key,{k:z["top"] for k,z in probes[key].items()},flush=True)
    save(RUN/"swaps.json",probes)
    docs=pool(True)
    prompts,rows=[],[]
    for d in docs:
        ids=codec.encode(d)
        if len(ids)>=256:
            rows.append(ids[:256])
            s=b" ".join(d.split()[:8])
            if len(prompts)<16 and len(codec.encode(s))<=31:
                prompts.append(s)
            if len(rows)==512:
                break
    if len(rows)!=512 or len(prompts)!=16:
        raise ValueError("insufficient validation data")
    report={"eligible":len(docs),"validation":text_loss(models,codec,rows,True)}
    print(report,flush=True)
    matches=json.loads((RUN/"books.json").read_text())
    for number in BOOKS:
        if matches[str(number)]["training_overlap_50"]:
            raise ValueError("overlap",number)
        ids=codec.encode(work(number))
        rows=[ids[k:k+256] for k in range(0,len(ids)-255,256)]
        report[number]=text_loss(models,codec,rows)
        print(number,report[number],flush=True)
    save(RUN/"transfer.json",report)
    draws=[]
    for name,path in PATHS.items():
        net=verified(path)
        repeats=total=0
        for i,prompt in enumerate(prompts):
            seed=27100+i
            raw,ids,stop=net.sample(prompt,seed,192)
            grams=list(zip(ids,ids[1:],ids[2:],ids[3:]))
            repeats+=len(grams)-len(set(grams))
            total+=len(grams)
            draws.append(dict(model=name,seed=seed,prompt=prompt.decode(),stop=stop,
                              tokens=len(ids),hex=raw.hex(),text=raw.decode(errors="replace")))
        print(name,repeats,total,flush=True)
    save(RUN/"draws.json",draws)


if __name__=="__main__":
    run()
