"""Two CPU continuation arms. The auxiliary loss never enters inference."""
import argparse
from hashlib import sha256
from random import Random
import math
import json
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from inference import HERE, verified
from prepare import normalize, OUT
from sources import read
from span import init, optimizer
from tokens import BOS, EOS, PAD, FIRST, V
from windows import save

RUN = OUT/"recall"
SPAN = HERE/"checkpoints/span"
PIN = "57f75f7da7bc093bdeecc914ad24b7e35e0de6c805defd40d59dd7a01ffcaf82"
STEPS = 1536
BATCH = 4
NATURAL = ("train","additional","more")
PAST = ("valid","second","third","continuity","replication","recurrence")


def pool(test):
    earlier = NATURAL+PAST+(("recall_fit",) if test else ("recall_test",))
    seen = {normalize(r)[1] for k in earlier for r in read(k)}
    docs = []
    for x in read("recall_test" if test else "recall_fit"):
        d,h = normalize(x)
        if d and h not in seen:
            docs.append(d)
            seen.add(h)
    Random(922 if test else 918).shuffle(docs)
    return docs


def prepare(wide=False):
    width=256 if wide else 128
    stem="full" if wide else "text"
    docs = pool(False)
    if len(docs)<STEPS*BATCH:
        raise ValueError("insufficient data")
    codec = verified(SPAN).codec
    rng = Random(914)
    rows = np.full((STEPS*BATCH,width+1),PAD,dtype="<u2")
    for row,doc in zip(rows,docs):
        x = [BOS,*codec.encode(doc),EOS]
        a = rng.randrange(max(1,len(x)-width))
        y = x[a:a+width+1]
        row[:len(y)] = y
    RUN.mkdir(exist_ok=True,parents=True)
    np.save(RUN/(stem+".npy"),rows,allow_pickle=False)
    save(RUN/(stem+".json"),dict(eligible=len(docs),targets=int((rows[:,1:]!=PAD).sum()),
                               sha256=sha256(rows.tobytes()).hexdigest()))


def vocabulary():
    # Completely withhold a fifth of the merge IDs from auxiliary examples.
    # These IDs are still available in the natural text and model vocabulary.
    ids = list(range(FIRST,V))
    Random(561).shuffle(ids)
    return ids[204:],ids[:204]


def exercise(rng,step,vocab,wide=False):
    length = rng.choice([24,32,48] if step<450 else [32,48,64,96] if step<950
                        else [48,80,112,144,176])
    if wide:
        length += rng.randrange(2)
    seq = []
    for _ in range(6):
        base = rng.sample(vocab,length)
        # Use each query only once. The answer has only one occurrence before it.
        if not wide:
            indices = rng.sample(range(0,length,2),min(16,length//2))
        else:
            # A random matching of adjacent, nonoverlapping pairs can use either phase.
            count=min(12,(length-1)//3)
            indices=[i+k for k,i in enumerate(sorted(rng.sample(range(length-count),count)))]
            rng.shuffle(indices)
        seq.append([BOS]+base+[v for j in indices for v in base[j:j+2]])
    x = torch.tensor(seq)
    return x[:,:-1],x[:,length+2::2],length+1


def fit(aux,wide=False):
    width=256 if wide else 128
    stem="full" if wide else "text"
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    a = np.load(RUN/(stem+".npy"),allow_pickle=False)
    meta=json.loads((RUN/(stem+".json")).read_bytes())
    if sha256(a.tobytes()).hexdigest()!=meta["sha256"]:
        raise ValueError("text digest")
    if a.shape!=(STEPS*BATCH,width+1) or a.dtype!=np.dtype("<u2"):
        raise ValueError("text shape")
    model = init(256,SPAN,PIN)
    opt = optimizer(model)
    rng = Random(912)
    tokens = vocabulary()[0]
    path = RUN/("association" if aux else "natural")
    if wide:
        path = RUN/("varied" if aux else "full")
    path.mkdir(exist_ok=True)
    start = time.perf_counter()
    trace = []
    natural = synthetic = inputs = hits = tested = 0
    for i in range(STEPS):
        batch = torch.from_numpy(a[i*BATCH:(i+1)*BATCH].astype("int64"))
        natural += int((batch[:,1:]!=PAD).sum())
        lr = (.00020 if wide else .00040)*min(1,(i+1)/80)*(.18+.82*(1+math.cos(math.pi*i/STEPS))/2)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        language = model.loss(batch)
        loss = language
        if aux:
            x,y,j = exercise(rng,i,tokens,wide)
            pred = model(x)[:,j::2,:]
            if pred.shape[:2]!=y.shape:
                raise ValueError("alignment")
            retrieval = F.cross_entropy(pred.flatten(0,1),y.flatten())
            loss = loss+.35*retrieval
            synthetic += y.numel()
            inputs += x.numel()
            hits += int((pred.detach().argmax(-1)==y).sum())
            tested += y.numel()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if (i+1)%128==0:
            trace.append(dict(update=i+1,elapsed=round(time.perf_counter()-start,2),
                              last_text_bits=language.item()/math.log(2),
                              train_hits=hits,train_trials=tested))
            print(path.name,trace[-1],flush=True)
            hits=tested=0
    model.save(path/"direct.rbt")
    shutil.copyfile(SPAN/"pairs.json",path/"pairs.json")
    def digest(k):return sha256((path/k).read_bytes()).hexdigest()
    save(path/"manifest.json",{"architecture":[1280,128,4,4,256],
                              **{k:digest(k) for k in ["direct.rbt","pairs.json"]}})
    save(path/"fit.json",dict(parent=PIN,parameters=sum(p.numel() for p in model.parameters()),
          final=digest("direct.rbt"),text_sha256=sha256(a.tobytes()).hexdigest(),natural=natural,
          auxiliary=synthetic,extra_inputs=inputs,torch=torch.__version__,trace=trace))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("step",choices=("prepare","association","natural","prepare-full","full","varied"))
    step=ap.parse_args().step
    if step.startswith("prepare"):
        prepare(step=="prepare-full")
    else:
        fit(step in ("association","varied"),step in ("full","varied"))
