"""Exploratory balance check, new documents, selected after the main analysis."""
from hashlib import sha256
from random import Random
import json

import numpy as np
from inference import HERE,verified
from links_data import DEST,select,normalize,SOURCES,read,load,save
from links_baselines import recent
from links_score import single
from student import Student,LINKS,CONTROLS


def prepare():
    seen={normalize(raw)[1] for k in SOURCES if k!="links_test" for raw in read(k)}
    prompts={tuple(r["ids"]) for k in ("fit","test","plain") for r in load(k)}
    blocked={r["doc"] for k in ("test","plain") for r in load(k)}
    pool=[]
    for raw in read("links_test"):
        doc,h=normalize(raw)
        if doc and h not in seen:
            seen.add(h)
            if sha256(doc).hexdigest() not in blocked:
                pool.append(doc)
    Random(7189).shuffle(pool)
    bins=[[] for _ in range(4)]
    codec=verified(HERE/"checkpoints/span").codec
    for doc in pool:
        r=select(codec,doc)
        if r and tuple(r["ids"]) not in prompts:
            prompts.add(tuple(r["ids"]))
            bins[2*r["target"]+int(recent(r))].append(dict(doc=sha256(doc).hexdigest(),**r))
        if min(map(len,bins))>=96:
            break
    take=min(map(len,bins))
    if take<16:
        raise ValueError("insufficient independent prompts",[len(b) for b in bins])
    print("cases per cell",take,flush=True)
    return [r for b in bins for r in b[:take]]


def contrast(values):
    rng=np.random.default_rng(2387)
    cells=values.reshape(4,-1)
    draws=np.stack([c[rng.integers(len(c),size=(4000,len(c)))].mean(axis=1) for c in cells])
    return dict(change=float(values.mean()),interval=np.quantile(draws.mean(axis=0),[.025,.975]).tolist())


def summarize(table):
    stats={}
    data={key:np.array(rows) for key,rows in table.items()}
    for k,x in data.items():
        stats[k]=dict(bits=float(x[:,0].mean()),forced=float(x[:,1].mean()),
            first=float(x[:,2].mean()),swapped=float(x[:,4].mean()),
            by_cell=x[:,1].reshape(4,-1).mean(axis=1).tolist(),
            bits_over_chance=contrast(1-x[:,0]),
            accuracy_over_chance=contrast(x[:,1]-.5))
    gain=contrast(data["observed"][:,0]-data["aligned"][:,0])
    return dict(arms=stats,alignment_vs_observed=gain)


def balanced_card(report):
    return {"schema":"puffin.balance.v1","size":384,"arms":{
        name:dict(weights=(verified(HERE/"checkpoints/span") if name=="span" else Student(name)).weights_sha256,
                  accuracy=d["forced"]) for name,d in report["arms"].items()}}


def main():
    cases=prepare()
    rows={}
    for k in ("span","mixed",*LINKS,*CONTROLS):
        m=verified(HERE/"checkpoints/span") if k=="span" else Student(k)
        rows[k]=[single(m,r) for r in cases]
        print(k,flush=True)
    report=summarize(rows)
    if len(cases)!=384:
        raise ValueError("balanced sample size")
    save(DEST/"balance_card.json",balanced_card(report))
    save(DEST/"challenge.json",dict(docs=[r["doc"] for r in cases],readings=rows,summary=report))


if __name__=="__main__":
    main()
