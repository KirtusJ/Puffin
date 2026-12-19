"""Post hoc exposure screen and student ownership diagnostic. No model updates."""
from hashlib import sha256
import json

import numpy as np
import torch

from distill import SPAN, NATURAL, PAST, normalize, pool, prune, reader, read
from inference import verified
from ownership import Batch, build, assess
from student import DATA, Student
from tokens import BOS
from transfer_books import words
from windows import save
from recall_fit import RUN


def exposure(meta):
    codec=verified(SPAN).codec
    candidates=pool(True)
    excluded={normalize(d)[1] for k in NATURAL+PAST+("recall_fit","recall_test") for d in read(k)}
    for d in read("tail"):
        doc,key=normalize(d)
        if doc and key not in excluded:
            excluded.add(key)
            candidates.append(doc)
    long=[]
    for d in candidates:
        ids=codec.encode(d)
        if len(ids)>=256:
            long.append((d,[BOS,*ids[:256]]))
        if len(long)==1024:
            break
    docs,rows=zip(*long[512:])
    if sha256(np.asarray(rows,dtype="<u2").tobytes()).hexdigest()!=meta["test_rows"]:
        raise ValueError("wrong test slice")
    test={normalize(d)[1] for d in docs}
    if len(test)!=512:
        raise ValueError("duplicate test")
    # For every 50 consecutive shared words, at least one aligned 25-word
    # anchor lands wholly inside the match. Check full words after any hit.
    index={}
    normalized=list(map(words,docs))
    for i,x in enumerate(normalized):
        for j in range(0,len(x)-24,25):
            index.setdefault(tuple(x[j:j+25]),[]).append((i,j))
    result={}
    for part in NATURAL+("recall_fit",):
        src=read(part)
        exact=set()
        shared=set()
        for d in src:
            key=normalize(d)[1]
            if key in test:
                exact.add(key)
            x=words(d)
            if len(x)<50:
                continue
            for j in range(len(x)-24):
                hits=index.get(tuple(x[j:j+25]))
                if hits:
                    for i,k in hits:
                        for shift in range(25):
                            a,b=j-shift,k-shift
                            if min(a,b)>=0 and a+50<=len(x) and x[a:a+50]==normalized[i][b:b+50]:
                                shared.add(i)
                                break
        result[part]=dict(documents=len(src),exact=len(exact),shared50=sorted(shared))
        print(part,len(exact),len(shared),flush=True)
    return result


@torch.no_grad()
def evaluate():
    torch.set_num_threads(1)
    report=json.loads((DATA/"result.json").read_bytes())
    folder=RUN/"distillation"
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/"exposure.json",exposure(report))
    q=Batch(verified(SPAN).codec)
    cases,n=build(q)
    out={}
    for arm in ("hard","mixed"):
        s=Student(arm)
        m=prune(reader(SPAN)).eval()
        # Rebuild training modules from the NumPy reader's actual arrays.
        arrays=[w for layer in s.blocks for w in layer]+[s.gain,s.pos,s.words]
        for (_,dst),src in zip(sorted(m.named_parameters()),arrays,strict=True):
            if dst.shape!=src.shape:
                raise ValueError("parameter shape")
            dst.copy_(torch.from_numpy(src.copy()))
        q.predict(m)
        gap=max(float(np.max(abs(s.forward(list(x),last=True)[0]-q.cache[x])))
                for x in tuple(q.cache)[::45])
        if gap>5e-5:
            raise ValueError("backend disagreement")
        groups=assess(q,cases)
        for r in groups.values():
            r["records_hex"]=r.pop("records").hex()
        out[arm]=dict(filler_tokens=n,probe_max=gap,groups=groups)
        print(arm,{k:v["complete"] for k,v in groups.items()},flush=True)
    save(folder/"ownership.json",out)


if __name__=="__main__":
    evaluate()
